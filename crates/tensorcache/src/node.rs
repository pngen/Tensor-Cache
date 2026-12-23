#![forbid(unsafe_code)]
//! A storage node.
//!
//! A node owns a local `TensorCache` and participates in the distributed
//! runtime by registering with the coordinator, serving peer fetches, storing
//! replicas, and participating in coordinator-driven migration. The node is
//! run as an independent OS process; its TCP server (peer + client protocol)
//! is wired up by the CLI, while this module holds the protocol logic and the
//! coordinator/peer interactions.

use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::compat::CompatKey;
use crate::crc::crc32c;
use crate::error::{Error, Result};
use crate::ident::{Address, ObjectId};
use crate::protocol::{read_frame, write_frame, Message};
use crate::runtime::TensorCache;
use crate::tiers::Tier;

/// How long a node waits for a peer or the coordinator: to connect, and for
/// each part of a request or an answer.
pub const RPC_TIMEOUT: Duration = Duration::from_secs(30);

/// Connect to a coordinator or node with a bounded wait for the connection and
/// for every read and write on it.
pub fn connect(addr: &str, timeout: Duration) -> Result<TcpStream> {
    let mut last = Error::Io(format!("{addr} has no address"));
    let resolved = addr
        .to_socket_addrs()
        .map_err(|e| Error::Io(format!("{addr}: {e}")))?;
    for socket in resolved {
        match TcpStream::connect_timeout(&socket, RPC_TIMEOUT) {
            Ok(stream) => {
                stream.set_read_timeout(Some(timeout))?;
                stream.set_write_timeout(Some(timeout))?;
                return Ok(stream);
            }
            Err(e) => last = Error::Io(format!("{socket}: {e}")),
        }
    }
    Err(last)
}

/// Whether the peer has ended a connection on which it has nothing to say.
fn has_ended(stream: &TcpStream) -> Result<bool> {
    stream.set_nonblocking(true)?;
    let peeked = stream.peek(&mut [0u8; 1]);
    stream.set_nonblocking(false)?;
    Ok(match peeked {
        Ok(n) => n == 0,
        Err(e) => e.kind() != std::io::ErrorKind::WouldBlock,
    })
}

/// A storage node identity and coordinator binding.
pub struct Node {
    pub node_id: String,
    pub node_addr: String,
    pub coordinator_addr: String,
    pub tc: TensorCache,
    pub lease_ns: u64,
}

impl Node {
    pub fn new(
        node_id: String,
        node_addr: String,
        coordinator_addr: String,
        tc: TensorCache,
        lease_ns: u64,
    ) -> Self {
        Node {
            node_id,
            node_addr,
            coordinator_addr,
            tc,
            lease_ns,
        }
    }

    fn connect(&self, addr: &str) -> Result<TcpStream> {
        connect(addr, RPC_TIMEOUT)
    }

    /// A one-request/one-response exchange with the coordinator.
    fn coordinator_roundtrip(&self, req: &Message) -> Result<Message> {
        let mut stream = self.connect(&self.coordinator_addr)?;
        write_frame(&mut stream, req)?;
        let (t, payload) = read_frame(&mut stream)?
            .ok_or_else(|| Error::Protocol("coordinator closed connection".into()))?;
        Message::decode(t, &payload)
    }

    /// Register with the coordinator and receive the authority Hello.
    pub fn register(&self) -> Result<Message> {
        self.coordinator_roundtrip(&Message::Register {
            node_id: self.node_id.clone(),
            addr: self.node_addr.clone(),
        })
    }

    /// Tell the coordinator that this node is alive in `epoch`, and register
    /// again when the coordinator does not know it, as after a restart.
    /// Returns the current epoch.
    pub fn keep_registered(&self, epoch: u64) -> Result<u64> {
        let alive = Message::Heartbeat {
            node_id: self.node_id.clone(),
            epoch,
        };
        let reply = match self.coordinator_roundtrip(&alive)? {
            Message::Error { .. } => self.register()?,
            other => other,
        };
        match reply {
            Message::Hello { epoch, .. } => Ok(epoch),
            Message::Error { message, .. } => Err(Error::Authority(message)),
            other => Err(Error::Protocol(format!(
                "unexpected heartbeat reply {:?}",
                other.msg_type()
            ))),
        }
    }

    /// Whether this node holds the object for exactly this compatibility key.
    /// `Ok(false)` means it does not hold the object at all.
    fn holds(&self, oid: &ObjectId, compat: &CompatKey) -> Result<bool> {
        match self.tc.entry_compat_id(oid) {
            Ok(stored) if stored == compat.compat_id() => Ok(true),
            Ok(_) => Err(Error::Compatibility(format!(
                "object {oid} is not compatible with request"
            ))),
            Err(Error::NotFound(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Handle an inbound message on the peer/client server, returning responses.
    /// `owner_fence` is the last fence the node has observed for any owned
    /// object (used for migration requests).
    pub fn handle_peer(&self, msg: &Message) -> Result<Vec<Message>> {
        match msg {
            Message::Register { .. } => Err(Error::Protocol("nodes do not serve Register".into())),
            Message::Store {
                namespace,
                key,
                generation,
                data,
                crc,
                compat,
                source,
            } => {
                let expected = crc32c(data);
                if *crc != expected {
                    return Err(Error::Integrity("Store payload CRC mismatch".into()));
                }
                let compat_key = CompatKey::decode(compat)?;
                let oid = Address::new(namespace.clone(), key.clone(), *generation).object_id();
                match self
                    .tc
                    .register(namespace, key, *generation, compat_key.clone(), data)
                {
                    Ok(_) => {}
                    Err(Error::Exists(_)) => {
                        // Idempotent replica store: the new owner may already hold
                        // a replica. Verify compatibility and byte-equality.
                        let stored = self.tc.entry_compat_id(&oid)?;
                        if stored != compat_key.compat_id() {
                            return Err(Error::Compatibility(
                                "store conflicts with an existing incompatible object".into(),
                            ));
                        }
                        let existing = self.tc.read(&oid)?;
                        if existing != *data {
                            return Err(Error::Integrity(
                                "store payload differs from the existing object".into(),
                            ));
                        }
                    }
                    Err(e) => return Err(e),
                }
                // If this object is not yet owned, the first writer becomes owner.
                let lk = self.coordinator_roundtrip(&Message::Lookup {
                    namespace: namespace.clone(),
                    key: key.clone(),
                    generation: *generation,
                    compat: compat.clone(),
                })?;
                let answer = match lk {
                    Message::LookupResult { found: false, .. } => {
                        self.coordinator_roundtrip(&Message::Create {
                            namespace: namespace.clone(),
                            key: key.clone(),
                            generation: *generation,
                            byte_len: data.len() as u64,
                            compat: compat.clone(),
                            node_id: self.node_id.clone(),
                        })?
                    }
                    other => other,
                };
                match answer {
                    Message::LookupResult { .. } | Message::CreateAck { .. } => {}
                    // Another node became the owner in the meantime; this one
                    // holds a replica.
                    Message::Error { code, .. } if code == "authority" => {}
                    // Without an owner on record nobody would find the object.
                    Message::Error { message, .. } => {
                        return Err(Error::Protocol(format!(
                            "the coordinator did not record the object: {message}"
                        )))
                    }
                    other => {
                        return Err(Error::Protocol(format!(
                            "unexpected coordinator reply {:?}",
                            other.msg_type()
                        )))
                    }
                }
                let _ = source;
                Ok(vec![Message::StoreAck {
                    object_id: oid.to_hex(),
                }])
            }
            Message::Fetch { object_id, compat } => {
                let oid = ObjectId::from_hex(object_id)?;
                // Only serve if the object is actually present.
                if !self.holds(&oid, &CompatKey::decode(compat)?)? {
                    return Err(Error::NotFound(format!("object {oid}")));
                }
                // A host copy serves the next request faster, but the host tier
                // may have no room for one.
                let bytes = self
                    .tc
                    .restore(&oid, &Tier::Host)
                    .or_else(|_| self.tc.read(&oid))?;
                let crc = crc32c(&bytes);
                Ok(vec![Message::FetchReply {
                    object_id: object_id.clone(),
                    data: bytes,
                    crc,
                }])
            }
            Message::Lookup {
                namespace,
                key,
                generation,
                compat,
            } => {
                let lk = self.coordinator_roundtrip(&Message::Lookup {
                    namespace: namespace.clone(),
                    key: key.clone(),
                    generation: *generation,
                    compat: compat.clone(),
                })?;
                match lk {
                    Message::LookupResult {
                        found: true,
                        owner,
                        owner_addr,
                        generation,
                    } => {
                        let compat_key = CompatKey::decode(compat)?;
                        let oid =
                            Address::new(namespace.clone(), key.clone(), generation).object_id();
                        let held = self.holds(&oid, &compat_key)?;
                        if held {
                            // Counts as a reuse, which keeps the object longer.
                            let _ = self.tc.lookup(namespace, key, generation, &compat_key);
                        }
                        if owner.as_deref() == Some(self.node_id.as_str()) {
                            // An owner that evicted the object, or lost it in
                            // a restart, has nothing to offer: it is a miss.
                            Ok(vec![Message::LookupResult {
                                found: held,
                                owner: owner.filter(|_| held),
                                owner_addr: held.then(|| self.node_addr.clone()),
                                generation,
                            }])
                        } else if let Some(addr) = owner_addr {
                            // Fetch from the owner and store a local replica.
                            if !held {
                                let data = self.fetch_from(&addr, &oid.to_hex(), compat)?;
                                let _ = self
                                    .tc
                                    .register(namespace, key, generation, compat_key, &data);
                            }
                            Ok(vec![Message::LookupResult {
                                found: true,
                                owner,
                                owner_addr: Some(addr),
                                generation,
                            }])
                        } else {
                            Ok(vec![Message::LookupResult {
                                found: true,
                                owner,
                                owner_addr: None,
                                generation,
                            }])
                        }
                    }
                    Message::LookupResult {
                        found: false,
                        generation,
                        ..
                    } => Ok(vec![Message::LookupResult {
                        found: false,
                        owner: None,
                        owner_addr: None,
                        generation,
                    }]),
                    other => Err(Error::Protocol(format!(
                        "unexpected coordinator reply {:?}",
                        other.msg_type()
                    ))),
                }
            }
            Message::CreateAck {
                object_id,
                epoch,
                fence,
                owner,
            } => {
                // A client result; used internally. Expose as-is for the caller.
                Ok(vec![Message::CreateAck {
                    object_id: object_id.clone(),
                    epoch: *epoch,
                    fence: *fence,
                    owner: owner.clone(),
                }])
            }
            Message::Migrate {
                object_id,
                new_owner,
                new_owner_addr,
                fence,
            } => {
                self.migrate(object_id, new_owner, new_owner_addr, *fence)?;
                Ok(vec![Message::MigrateAck {
                    object_id: object_id.clone(),
                    new_owner: new_owner.clone(),
                    fence: *fence,
                }])
            }
            _ => Ok(vec![Message::Error {
                code: "unsupported".into(),
                message: format!("node does not handle {}", msg.msg_type().tag()),
            }]),
        }
    }

    /// Fetch an object's bytes from a peer node (owner).
    pub fn fetch_from(&self, owner_addr: &str, object_id: &str, compat: &[u8]) -> Result<Vec<u8>> {
        let mut stream = self.connect(owner_addr)?;
        write_frame(
            &mut stream,
            &Message::Fetch {
                object_id: object_id.to_string(),
                compat: compat.to_vec(),
            },
        )?;
        let (t, payload) = read_frame(&mut stream)?
            .ok_or_else(|| Error::Protocol("owner closed connection".into()))?;
        match Message::decode(t, &payload)? {
            Message::FetchReply {
                object_id: answered,
                data,
                crc,
            } => {
                // The caller caches the bytes under the object it asked for.
                if answered != object_id {
                    return Err(Error::Protocol(format!(
                        "the owner answered for object {answered}"
                    )));
                }
                if crc32c(&data) != crc {
                    return Err(Error::Integrity("fetch payload CRC mismatch".into()));
                }
                Ok(data)
            }
            Message::Error { message, .. } => Err(Error::Protocol(message)),
            other => Err(Error::Protocol(format!(
                "unexpected fetch reply {:?}",
                other.msg_type()
            ))),
        }
    }

    /// Push an object to a peer node (used during migration).
    pub fn store_to(
        &self,
        peer_addr: &str,
        namespace: &str,
        key: &str,
        generation: u64,
        compat: &[u8],
        data: &[u8],
    ) -> Result<()> {
        let mut stream = self.connect(peer_addr)?;
        let crc = crc32c(data);
        write_frame(
            &mut stream,
            &Message::Store {
                namespace: namespace.to_string(),
                key: key.to_string(),
                generation,
                data: data.to_vec(),
                crc,
                compat: compat.to_vec(),
                source: self.node_id.clone(),
            },
        )?;
        let (t, payload) = read_frame(&mut stream)?
            .ok_or_else(|| Error::Protocol("peer closed connection".into()))?;
        match Message::decode(t, &payload)? {
            Message::StoreAck { .. } => Ok(()),
            Message::Error { message, .. } => Err(Error::Protocol(format!(
                "store rejected by peer: {message}"
            ))),
            other => Err(Error::Protocol(format!(
                "unexpected store reply {:?}",
                other.msg_type()
            ))),
        }
    }

    /// Drive a coordinator-authorized migration of `object_id` to `new_owner`.
    pub fn migrate(
        &self,
        object_id: &str,
        new_owner: &str,
        new_owner_addr: &str,
        fence: u64,
    ) -> Result<()> {
        let mut stream = self.connect(&self.coordinator_addr)?;
        write_frame(
            &mut stream,
            &Message::Migrate {
                object_id: object_id.to_string(),
                new_owner: new_owner.to_string(),
                new_owner_addr: new_owner_addr.to_string(),
                fence,
            },
        )?;
        let (t, payload) = read_frame(&mut stream)?
            .ok_or_else(|| Error::Protocol("coordinator closed during migration".into()))?;
        let instr = Message::decode(t, &payload)?;
        match instr {
            Message::Migrate {
                object_id,
                new_owner,
                new_owner_addr,
                fence,
            } => {
                // Read the local object and push it to the new owner, at the
                // address the coordinator names for it. The address passed in
                // by the requester is only what the coordinator falls back to
                // for a node it does not know.
                let oid = ObjectId::from_hex(&object_id)?;
                let meta = self.tc.metadata(&oid)?;
                let compat = self.tc.entry_compat(&oid)?;
                let data = self.tc.read(&oid)?;
                self.store_to(
                    &new_owner_addr,
                    &meta.namespace,
                    &meta.key,
                    meta.generation,
                    &compat.encode(),
                    &data,
                )?;
                // Acknowledge to the coordinator, on the same connection unless
                // it has ended during the transfer: the coordinator closes one
                // that is idle for too long, and all of them when it stops. An
                // acknowledgement sent there would be lost without an error.
                if has_ended(&stream)? {
                    stream = self.connect(&self.coordinator_addr)?;
                }
                write_frame(
                    &mut stream,
                    &Message::MigrateAck {
                        object_id,
                        new_owner: new_owner.clone(),
                        fence,
                    },
                )?;
                // Ownership has moved only once the coordinator has taken the
                // acknowledgement. It answers one it rejects with an error and
                // is silent about one it accepts. The end of the connection
                // proves nothing, because a coordinator that stopped ends it
                // too, so ask for the owner before reporting the migration as
                // done.
                write_frame(
                    &mut stream,
                    &Message::Lookup {
                        namespace: meta.namespace,
                        key: meta.key,
                        generation: meta.generation,
                        compat: compat.encode(),
                    },
                )?;
                let (t, payload) = read_frame(&mut stream)?.ok_or_else(|| {
                    Error::Migration("coordinator closed before it confirmed the migration".into())
                })?;
                match Message::decode(t, &payload)? {
                    Message::LookupResult { owner, .. } if owner.as_ref() == Some(&new_owner) => {
                        Ok(())
                    }
                    Message::LookupResult { .. } => Err(Error::Migration(format!(
                        "the coordinator did not record {new_owner} as the owner"
                    ))),
                    Message::Error { message, .. } => Err(Error::Migration(format!(
                        "coordinator rejected the migration: {message}"
                    ))),
                    other => Err(Error::Protocol(format!(
                        "unexpected migrate-ack reply {:?}",
                        other.msg_type()
                    ))),
                }
            }
            Message::Error { message, .. } => Err(Error::Protocol(message)),
            other => Err(Error::Protocol(format!(
                "unexpected migrate reply {:?}",
                other.msg_type()
            ))),
        }
    }
}

/// Parse a "node" reference: a node id and a peer address, e.g. "n1@127.0.0.1:9001".
pub fn parse_node_ref(s: &str) -> Result<(String, String)> {
    let (id, addr) = s
        .split_once('@')
        .ok_or_else(|| Error::InvalidArgument("node reference must be id@addr".into()))?;
    Ok((id.to_string(), addr.to_string()))
}

// Re-export MsgType for convenience (used by the CLI).
pub use crate::protocol::MsgType;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::Coordinator;
    use crate::dtype::Dtype;
    use crate::geometry::{Layout, Shape};
    use crate::runtime::RuntimeConfig;
    use std::net::TcpListener;
    use std::thread::JoinHandle;

    fn listener() -> (TcpListener, String) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        (l, addr)
    }

    /// A node that holds one object and talks to `coordinator_addr`.
    fn node_with_object(coordinator_addr: String) -> (Node, String) {
        let tc = TensorCache::new(RuntimeConfig {
            host_capacity: 1 << 20,
            ..Default::default()
        })
        .unwrap();
        let compat = CompatKey {
            dtype: Dtype::F32,
            shape: Shape::new(vec![16, 16]).unwrap(),
            layout: Layout::RowMajor,
            model: Some("node-test".into()),
            ..Default::default()
        };
        let data: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        let oid = tc.register("ns", "k", 1, compat, &data).unwrap();
        let node = Node::new(
            "n1".into(),
            "127.0.0.1:1".into(),
            coordinator_addr,
            tc,
            1_000_000_000,
        );
        (node, oid.to_hex())
    }

    /// A peer that acknowledges every Store it is sent and reports how many
    /// it received. It stops at the first connection that sends nothing.
    fn spawn_peer(listener: TcpListener) -> JoinHandle<usize> {
        std::thread::spawn(move || {
            let mut stores = 0;
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let Ok(Some((t, payload))) = read_frame(&mut stream) else {
                    break;
                };
                if let Ok(Message::Store {
                    namespace,
                    key,
                    generation,
                    ..
                }) = Message::decode(t, &payload)
                {
                    stores += 1;
                    let object_id = Address::new(namespace, key, generation)
                        .object_id()
                        .to_hex();
                    let _ = write_frame(&mut stream, &Message::StoreAck { object_id });
                }
            }
            stores
        })
    }

    fn stop_peer(addr: &str, peer: JoinHandle<usize>) -> usize {
        // A connection that sends nothing ends the peer's accept loop.
        drop(TcpStream::connect(addr));
        peer.join().unwrap()
    }

    /// What a coordinator does with the acknowledgement of a migration.
    #[derive(Clone, Copy, PartialEq)]
    enum OnAck {
        Accept,
        Reject,
        /// It stops before it has recorded the new owner.
        Stop,
    }

    /// A coordinator that answers one Migrate request with an instruction for
    /// `target_addr`, takes the node's acknowledgement and then answers a
    /// question for the owner. Reports whether an acknowledgement arrived.
    fn spawn_coordinator(
        listener: TcpListener,
        target_addr: String,
        on_ack: OnAck,
    ) -> JoinHandle<bool> {
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return false;
            };
            let Ok(Some((t, payload))) = read_frame(&mut stream) else {
                return false;
            };
            let Ok(Message::Migrate {
                object_id,
                new_owner,
                fence,
                ..
            }) = Message::decode(t, &payload)
            else {
                return false;
            };
            let _ = write_frame(
                &mut stream,
                &Message::Migrate {
                    object_id,
                    new_owner: new_owner.clone(),
                    new_owner_addr: target_addr,
                    fence: fence + 1,
                },
            );
            let acked = matches!(read_frame(&mut stream), Ok(Some((MsgType::MigrateAck, _))));
            if !acked || on_ack == OnAck::Stop {
                return acked;
            }
            let mut owner = new_owner;
            if on_ack == OnAck::Reject {
                owner = "n1".into();
                let _ = write_frame(
                    &mut stream,
                    &Message::Error {
                        code: "authority".into(),
                        message: "migration ack mismatch".into(),
                    },
                );
            }
            if let Ok(Some((MsgType::Lookup, _))) = read_frame(&mut stream) {
                let _ = write_frame(
                    &mut stream,
                    &Message::LookupResult {
                        found: true,
                        owner: Some(owner),
                        owner_addr: None,
                        generation: 1,
                    },
                );
            }
            acked
        })
    }

    #[test]
    fn migration_pushes_the_object_to_the_address_the_coordinator_names() {
        let (coord_listener, coord_addr) = listener();
        // Where the coordinator says the new owner is, and what the requester
        // claimed instead.
        let (owner_listener, owner_addr) = listener();
        let (other_listener, other_addr) = listener();
        let coordinator = spawn_coordinator(coord_listener, owner_addr.clone(), OnAck::Accept);
        let owner = spawn_peer(owner_listener);
        let other = spawn_peer(other_listener);
        let (node, oid) = node_with_object(coord_addr);

        let result = node.migrate(&oid, "n2", &other_addr, 0);
        let acked = coordinator.join().unwrap();
        let at_owner = stop_peer(&owner_addr, owner);
        let at_other = stop_peer(&other_addr, other);

        result.unwrap();
        assert!(acked);
        assert_eq!(
            (at_owner, at_other),
            (1, 0),
            "the object must reach the coordinator's target, and only it"
        );
    }

    #[test]
    fn migration_fails_when_the_coordinator_rejects_the_acknowledgement() {
        let (coord_listener, coord_addr) = listener();
        let (owner_listener, owner_addr) = listener();
        let coordinator = spawn_coordinator(coord_listener, owner_addr.clone(), OnAck::Reject);
        let owner = spawn_peer(owner_listener);
        let (node, oid) = node_with_object(coord_addr);

        let result = node.migrate(&oid, "n2", &owner_addr, 0);
        let acked = coordinator.join().unwrap();
        let stored = stop_peer(&owner_addr, owner);

        assert!(acked, "the acknowledgement reaches the coordinator");
        assert_eq!(stored, 1);
        assert!(
            matches!(result, Err(Error::Migration(_))),
            "ownership did not move, so the migration must not succeed: {result:?}"
        );
    }

    #[test]
    fn migration_moves_ownership_after_the_coordinator_ended_the_connection() {
        let (coord_listener, coord_addr) = listener();
        let (owner_listener, owner_addr) = listener();
        let (node, oid) = node_with_object(coord_addr.clone());
        let mut c = Coordinator::new(1_000_000_000);
        c.handle(&Message::Create {
            namespace: "ns".into(),
            key: "k".into(),
            generation: 1,
            byte_len: 1024,
            compat: vec![],
            node_id: "n1".into(),
        })
        .unwrap();
        let (ended, connection_ended) = std::sync::mpsc::channel();
        let coordinator = std::thread::spawn(move || {
            let mut first = coord_listener.accept().unwrap().0;
            let (t, payload) = read_frame(&mut first).unwrap().unwrap();
            let reply = c.handle(&Message::decode(t, &payload).unwrap()).unwrap();
            write_frame(&mut first, &reply[0]).unwrap();
            // As after its idle limit. What arrives here now is never read.
            first.shutdown(std::net::Shutdown::Write).unwrap();
            ended.send(()).unwrap();
            let mut second = coord_listener.accept().unwrap().0;
            while let Ok(Some((t, payload))) = read_frame(&mut second) {
                for reply in c.handle(&Message::decode(t, &payload).unwrap()).unwrap() {
                    write_frame(&mut second, &reply).unwrap();
                }
            }
            (c, coord_listener)
        });
        let owner = std::thread::spawn(move || {
            let mut stream = owner_listener.accept().unwrap().0;
            read_frame(&mut stream).unwrap().unwrap();
            connection_ended.recv().unwrap();
            let object_id = String::new();
            write_frame(&mut stream, &Message::StoreAck { object_id }).unwrap();
        });

        let result = node.migrate(&oid, "n2", &owner_addr, 0);
        // Ends the wait for a second connection when the node opened none.
        drop(TcpStream::connect(&coord_addr));
        let (mut c, _listener) = coordinator.join().unwrap();
        owner.join().unwrap();

        result.unwrap();
        let found = c
            .handle(&Message::Lookup {
                namespace: "ns".into(),
                key: "k".into(),
                generation: 1,
                compat: vec![],
            })
            .unwrap();
        assert!(
            matches!(&found[0], Message::LookupResult { owner: Some(o), .. } if o == "n2"),
            "the migration succeeded and the owner is still {found:?}"
        );
    }

    #[test]
    fn migration_fails_when_the_coordinator_stops_before_it_confirms() {
        let (coord_listener, coord_addr) = listener();
        let (owner_listener, owner_addr) = listener();
        let coordinator = spawn_coordinator(coord_listener, owner_addr.clone(), OnAck::Stop);
        let owner = spawn_peer(owner_listener);
        let (node, oid) = node_with_object(coord_addr);

        let result = node.migrate(&oid, "n2", &owner_addr, 0);
        let acked = coordinator.join().unwrap();
        stop_peer(&owner_addr, owner);

        assert!(acked, "the acknowledgement reaches the coordinator");
        assert!(
            result.is_err(),
            "nobody confirmed the new owner, so the migration must not succeed"
        );
    }

    #[test]
    fn a_fetch_answer_for_another_object_is_refused() {
        let (owner_listener, owner_addr) = listener();
        let owner = std::thread::spawn(move || {
            let (mut stream, _) = owner_listener.accept().unwrap();
            read_frame(&mut stream).unwrap();
            let data = vec![7u8; 1024];
            let crc = crc32c(&data);
            let object_id = Address::new("ns", "other", 1).object_id().to_hex();
            let reply = Message::FetchReply {
                object_id,
                data,
                crc,
            };
            write_frame(&mut stream, &reply).unwrap();
        });
        let (node, oid) = node_with_object("127.0.0.1:1".into());

        let result = node.fetch_from(&owner_addr, &oid, &[]);
        owner.join().unwrap();
        assert!(matches!(result, Err(Error::Protocol(_))), "{result:?}");
    }
}
