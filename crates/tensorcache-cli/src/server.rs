//! Coordinator and node server processes, plus the client-driven migrate
//! command. These run as independent OS processes over TCP.

use std::io::Write;
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tensorcache::coordinator::Coordinator;
use tensorcache::error::{Error, Result};
use tensorcache::node::{connect, Node};
use tensorcache::protocol::{read_frame, write_frame, Message};
use tensorcache::runtime::RuntimeConfig;
use tensorcache::runtime::TensorCache;

use crate::args;

/// Connections that a coordinator or node serves at the same time.
const MAX_CONNECTIONS: usize = 256;
/// A connection without a request for this long is closed.
const IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// How long a peer may take to accept a part of an answer.
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
/// Pause after a failed accept, for example when no handle is left.
const ACCEPT_RETRY_DELAY: Duration = Duration::from_millis(50);
/// Time between two heartbeats of a node.
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(2);

/// Client-driven migration: send a Migrate request to a node and await ack.
pub fn cmd_migrate(flags: &std::collections::HashMap<String, String>) -> Result<()> {
    let node_addr = args::req(flags, "node-addr")?;
    let object_id = args::req(flags, "object")?;
    let new_owner = args::req(flags, "to")?;
    let to_addr = args::req(flags, "to-addr")?;
    let fence = args::num(flags, "fence", 0)?;
    // The node answers when the whole object has been moved.
    let mut stream = connect(node_addr, Duration::from_secs(180))?;
    write_frame(
        &mut stream,
        &Message::Migrate {
            object_id: object_id.to_string(),
            new_owner: new_owner.to_string(),
            new_owner_addr: to_addr.to_string(),
            fence,
        },
    )?;
    let (t, payload) =
        read_frame(&mut stream)?.ok_or_else(|| Error::Protocol("node closed".into()))?;
    match Message::decode(t, &payload)? {
        Message::MigrateAck {
            object_id,
            new_owner,
            ..
        } => println!("migrated {object_id} to {new_owner}"),
        Message::Error { message, .. } => return Err(Error::Protocol(message)),
        other => {
            return Err(Error::Protocol(format!(
                "unexpected reply {:?}",
                other.msg_type()
            )))
        }
    }
    Ok(())
}

fn open_store(dir: &str, capacity: u64) -> Result<TensorCache> {
    let config = RuntimeConfig {
        host_capacity: capacity.max(1 << 20),
        persistent_path: Some(PathBuf::from(dir)),
        ..Default::default()
    };
    #[cfg(feature = "cuda")]
    let tc = {
        let cuda = tensorcache_cuda::CudaBackend::new(0, capacity.max(1 << 20))?;
        TensorCache::with_backends(config, vec![Box::new(cuda)])?
    };
    #[cfg(not(feature = "cuda"))]
    let tc = TensorCache::new(config)?;
    crate::commands::report_skipped(&tc);
    Ok(tc)
}

/// Write a line to the log. A closed log must not end the process.
fn log(line: std::fmt::Arguments<'_>) {
    let _ = writeln!(std::io::stderr(), "tensorcache {line}");
}

/// Accept connections for ever and answer each one on its own thread.
/// `answer` gets the address of the peer and the request.
fn serve<F>(listener: TcpListener, answer: F) -> Result<()>
where
    F: Fn(IpAddr, Message) -> Result<Vec<Message>> + Send + Sync + 'static,
{
    /// Gives the place of a connection back, also after a panic.
    struct Place(Arc<AtomicUsize>);
    impl Drop for Place {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let answer = Arc::new(answer);
    let open = Arc::new(AtomicUsize::new(0));
    loop {
        let (stream, peer) = match listener.accept() {
            Ok(accepted) => accepted,
            Err(_) => {
                std::thread::sleep(ACCEPT_RETRY_DELAY);
                continue;
            }
        };
        open.fetch_add(1, Ordering::SeqCst);
        let place = Place(Arc::clone(&open));
        if open.load(Ordering::SeqCst) > MAX_CONNECTIONS {
            continue; // Closes the connection.
        }
        let answer = Arc::clone(&answer);
        // Without a thread for it, the connection is closed as well.
        let _ = std::thread::Builder::new().spawn(move || {
            let _place = place;
            let _ = serve_connection(stream, peer.ip(), &*answer);
        });
    }
}

fn error_message(e: &Error) -> Message {
    Message::Error {
        code: e.kind().into(),
        message: e.to_string(),
    }
}

fn serve_connection(
    mut stream: TcpStream,
    peer: IpAddr,
    answer: &dyn Fn(IpAddr, Message) -> Result<Vec<Message>>,
) -> Result<()> {
    stream.set_read_timeout(Some(IDLE_TIMEOUT))?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    while let Ok(Some((t, payload))) = read_frame(&mut stream) {
        let msg = match Message::decode(t, &payload) {
            Ok(m) => m,
            Err(e) => {
                let _ = write_frame(
                    &mut stream,
                    &Message::Error {
                        code: "protocol".into(),
                        message: e.to_string(),
                    },
                );
                break;
            }
        };
        drop(payload);
        let responses = answer(peer, msg).unwrap_or_else(|e| vec![error_message(&e)]);
        for r in &responses {
            match write_frame(&mut stream, r) {
                // Too large for a frame: tell the peer instead of hanging up.
                Err(e @ Error::Protocol(_)) => write_frame(&mut stream, &error_message(&e))?,
                other => other?,
            }
        }
    }
    Ok(())
}

/// Run the coordinator server process.
pub fn run_coordinator(flags: &std::collections::HashMap<String, String>) -> Result<()> {
    let listen = args::req(flags, "listen")?;
    let lease_ns = args::num(flags, "lease-ns", 20_000_000_000)?;
    let listener = TcpListener::bind(listen)?;
    let mut coord = Coordinator::new(lease_ns);
    let snap = args::opt(flags, "snapshot").map(PathBuf::from);
    if let Some(p) = &snap {
        coord.load_state(p)?;
        // The new epoch counts from now on, also if nothing else changes
        // before the next restart.
        coord.save_state(p)?;
    }
    let coord = Mutex::new(coord);
    log(format_args!(
        "coordinator listening on {} (lease {lease_ns}ns)",
        listener.local_addr()?
    ));
    serve(listener, move |peer, mut msg| {
        if let Message::Register { addr, .. } = &mut msg {
            *addr = reachable_address(addr, peer);
        }
        coord
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .handle_durable(&msg, snap.as_deref())
    })
}

/// The address at which other nodes can reach a node. One that listens on all
/// interfaces only knows its port; its address is the one it connects from.
fn reachable_address(addr: &str, peer: IpAddr) -> String {
    match addr.parse::<SocketAddr>() {
        Ok(a) if a.ip().is_unspecified() => SocketAddr::new(peer, a.port()).to_string(),
        _ => addr.to_string(),
    }
}

/// Run a storage node server process.
pub fn run_node(flags: &std::collections::HashMap<String, String>) -> Result<()> {
    let node_id = args::req(flags, "id")?;
    let listen = args::req(flags, "listen")?;
    let coord_addr = args::req(flags, "coordinator")?;
    let store = args::req(flags, "store")?;
    let lease_ns = args::num(flags, "lease-ns", 20_000_000_000)?;
    let capacity = args::num(flags, "capacity", 1 << 30)?;
    // Peers may connect as soon as the node is registered, so it listens first.
    let listener = TcpListener::bind(listen)?;
    let local = listener.local_addr()?;
    let tc = open_store(store, capacity)?;
    let mut node = Node::new(
        node_id.to_string(),
        local.to_string(),
        coord_addr.to_string(),
        tc,
        lease_ns,
    );
    let mut epoch = match node.register() {
        Ok(Message::Hello {
            epoch,
            boot_id,
            node_id,
            addr,
            ..
        }) => {
            log(format_args!(
                "node {node_id} registered (epoch {epoch}, boot {boot_id})"
            ));
            node.node_addr = addr;
            epoch
        }
        Ok(Message::Error { message, .. }) => {
            return Err(Error::Authority(format!(
                "the coordinator refused the registration: {message}"
            )))
        }
        Ok(other) => {
            return Err(Error::Protocol(format!(
                "unexpected register reply {:?}",
                other.msg_type()
            )))
        }
        Err(e) => return Err(Error::Io(format!("coordinator handshake failed: {e}"))),
    };
    log(format_args!("node {node_id} serving on {local}"));
    let node = Arc::new(node);
    let registered = Arc::clone(&node);
    std::thread::Builder::new().spawn(move || {
        let mut reachable = true;
        loop {
            std::thread::sleep(HEARTBEAT_INTERVAL);
            match registered.keep_registered(epoch) {
                Ok(current) => {
                    if current != epoch || !reachable {
                        log(format_args!("node registered again (epoch {current})"));
                    }
                    epoch = current;
                    reachable = true;
                }
                Err(e) => {
                    if reachable {
                        log(format_args!("no answer from the coordinator: {e}"));
                    }
                    reachable = false;
                }
            }
        }
    })?;
    serve(listener, move |_, msg| node.handle_peer(&msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_node_on_all_interfaces_is_registered_with_its_own_address() {
        let peer: IpAddr = "10.1.2.3".parse().unwrap();
        let reachable = |addr: &str| reachable_address(addr, peer);
        assert_eq!(reachable("0.0.0.0:9001"), "10.1.2.3:9001");
        assert_eq!(reachable("[::]:9001"), "10.1.2.3:9001");
        assert_eq!(reachable("192.168.0.5:9001"), "192.168.0.5:9001");
        assert_eq!(reachable("node-a:9001"), "node-a:9001");
    }
}
