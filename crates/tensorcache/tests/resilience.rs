//! Tests for faults in eviction, durable storage, authority and framing.

use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use tensorcache::backend::{Backend, BackendId};
use tensorcache::backend_cpu::CpuBackend;
use tensorcache::compat::CompatKey;
use tensorcache::coordinator::Coordinator;
use tensorcache::error::Error;
use tensorcache::eviction::{keep_score, Evictable, EvictionPolicy};
use tensorcache::geometry::{Layout, Shape};
use tensorcache::hash::hash;
use tensorcache::ident::{Address, ObjectId};
use tensorcache::protocol::{write_frame, Message, MAX_FRAME};
use tensorcache::runtime::{RuntimeConfig, TensorCache};
use tensorcache::storage::{validate_block_list, BlockRef};
use tensorcache::tiers::Tier;

/// A directory of its own per test, removed at the end.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("tc-resilience-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
    fn blocks(&self) -> usize {
        files(&self.0.join("blocks"))
    }
    fn manifest(&self, oid: &ObjectId) -> PathBuf {
        self.0
            .join("manifests")
            .join(format!("{}.manifest", oid.to_hex()))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn files(dir: &Path) -> usize {
    std::fs::read_dir(dir).map(|d| d.count()).unwrap_or(0)
}

/// A runtime with 1024-byte blocks and the given tier capacities.
fn open(host: u64, store: Option<(&TempDir, u64)>) -> TensorCache {
    TensorCache::new(RuntimeConfig {
        block_size: 1024,
        host_capacity: host,
        persistent_path: store.map(|(d, _)| d.0.clone()),
        persistent_capacity: store.map_or(0, |(_, capacity)| capacity),
        ..Default::default()
    })
    .unwrap()
}

fn compat(bytes: usize) -> CompatKey {
    CompatKey {
        shape: Shape::new(vec![bytes as u64 / 4]).unwrap(),
        model: Some("m".into()),
        ..Default::default()
    }
}

/// Blocks of 1024 bytes, one per seed, that are equal for equal seeds only.
fn data(seeds: &[u8]) -> Vec<u8> {
    seeds
        .iter()
        .flat_map(|s| (0..1024u32).map(move |i| (i as u8).wrapping_mul(7) ^ s))
        .collect()
}

fn put(tc: &TensorCache, key: &str, seeds: &[u8]) -> Result<ObjectId, Error> {
    let bytes = data(seeds);
    tc.register("ns", key, 1, compat(bytes.len()), &bytes)
}

fn is_resident(tc: &TensorCache, oid: &ObjectId, tier: &Tier) -> bool {
    tc.metadata(oid)
        .is_ok_and(|m| m.placements.iter().any(|t| t == tier))
}

// ---------------- eviction ----------------

#[test]
fn stored_objects_make_room_for_new_ones() {
    let dir = TempDir::new("durable-evict");
    let tc = open(2048, Some((&dir, 1 << 20)));
    let a = put(&tc, "a", &[1]).unwrap();
    let b = put(&tc, "b", &[2]).unwrap();
    tc.persist(&a).unwrap();
    tc.persist(&b).unwrap();
    // The host tier is full of objects that also exist on disk.
    put(&tc, "c", &[3]).expect("the cache accepts nothing any more");
    for (oid, seed) in [(a, 1u8), (b, 2)] {
        assert!(tc.metadata(&oid).unwrap().durable);
        assert_eq!(tc.restore(&oid, &Tier::Persistent).unwrap(), data(&[seed]));
    }
    let r = tc.resources();
    assert_eq!(r.object_count, 3);
    assert!(r.host_used <= r.host_capacity);
}

#[test]
fn an_object_that_cannot_fit_evicts_nothing() {
    let tc = open(4096, None);
    let a = put(&tc, "a", &[1]).unwrap();
    let b = put(&tc, "b", &[2]).unwrap();
    let refused = put(&tc, "large", &[10, 11, 12, 13, 14]).unwrap_err();
    assert!(matches!(refused, Error::AdmissionRejected(_)));
    assert!(is_resident(&tc, &a, &Tier::Host), "the cache was emptied");
    assert!(is_resident(&tc, &b, &Tier::Host));
}

#[test]
fn a_restore_makes_room_in_the_host_tier() {
    let dir = TempDir::new("restore-room");
    let tc = open(2048, Some((&dir, 1 << 20)));
    let a = put(&tc, "a", &[1, 2]).unwrap();
    tc.persist(&a).unwrap();
    tc.evict(&a).unwrap();
    put(&tc, "b", &[3, 4]).unwrap();
    assert_eq!(tc.restore(&a, &Tier::Host).unwrap(), data(&[1, 2]));
    assert!(is_resident(&tc, &a, &Tier::Host));
    assert_eq!(tc.resources().host_used, 2048);
}

#[test]
fn host_pressure_keeps_the_device_copy() {
    let tc = open(2048, None);
    let device = Tier::Accelerator(BackendId::cpu(0));
    let a = put(&tc, "a", &[1, 2]).unwrap();
    tc.promote(&a, &device).unwrap();
    put(&tc, "b", &[3, 4]).unwrap();
    assert!(!is_resident(&tc, &a, &Tier::Host));
    assert!(is_resident(&tc, &a, &device), "the device copy was dropped");
    tc.verify(&a).unwrap();
}

#[test]
fn a_demoted_object_is_reported_as_durable() {
    let dir = TempDir::new("demote-durable");
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    let a = put(&tc, "a", &[1]).unwrap();
    assert!(!tc.metadata(&a).unwrap().durable);
    tc.demote(&a, &Tier::Host).unwrap();
    assert!(tc.metadata(&a).unwrap().durable);
}

#[test]
fn large_weights_keep_the_eviction_order() {
    let object = |reuse_count, reconstruction_cost_ns| Evictable {
        object_id: String::new(),
        bytes: 1024,
        reuse_count,
        age_seconds: 0,
        reconstruction_cost_ns,
        priority: 0,
        pressure: 0.0,
        durable: false,
    };
    let policy = EvictionPolicy {
        reuse_weight: u64::MAX,
        ..Default::default()
    };
    assert!(keep_score(&policy, &object(1, 0)) > keep_score(&policy, &object(0, 0)));
    let policy = EvictionPolicy::default();
    assert!(keep_score(&policy, &object(9, u64::MAX)) > keep_score(&policy, &object(9, 0)));
}

#[test]
fn parallel_allocations_are_all_counted() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 2000;
    let device = CpuBackend::new(0, 1 << 30);
    let start = std::sync::Barrier::new(THREADS);
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                start.wait();
                for _ in 0..ROUNDS {
                    // Never freed, so every byte has to be in the total.
                    device.allocate(16).unwrap();
                }
            });
        }
    });
    let expected = (THREADS * ROUNDS * 16) as u64;
    assert_eq!(device.bytes_allocated(), expected);
}

// ---------------- durable store ----------------

#[test]
fn a_failed_delete_leaves_the_object_complete() {
    let dir = TempDir::new("delete-fail");
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    let a = put(&tc, "a", &[1]).unwrap();
    tc.persist(&a).unwrap();
    // A directory in place of the record cannot be removed as a file.
    std::fs::remove_file(dir.manifest(&a)).unwrap();
    std::fs::create_dir_all(dir.manifest(&a).join("inside")).unwrap();
    assert!(tc.delete(&a).is_err(), "the record is still there");
    assert_eq!(dir.blocks(), 1, "the blocks went before the record");
    tc.verify(&a).unwrap();
}

#[test]
fn a_start_removes_blocks_without_a_record() {
    let dir = TempDir::new("orphans");
    {
        let tc = open(1 << 20, Some((&dir, 1 << 20)));
        tc.persist(&put(&tc, "a", &[1]).unwrap()).unwrap();
    }
    let orphan = data(&[99]);
    let path = dir.0.join("blocks").join(hash(&orphan).to_hex());
    std::fs::write(&path, &orphan).unwrap();
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    assert!(!path.exists(), "the block of an interrupted persist stays");
    assert_eq!(dir.blocks(), 1);
    tc.verify(&Address::new("ns", "a", 1).object_id()).unwrap();
}

#[test]
fn a_demotion_keeps_the_object_when_the_lower_copy_is_damaged() {
    let dir = TempDir::new("demote-damaged");
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    let a = put(&tc, "a", &[1]).unwrap();
    tc.persist(&a).unwrap();
    let path = dir.0.join("blocks").join(hash(&data(&[1])).to_hex());
    std::fs::write(&path, data(&[2])).unwrap();
    assert!(tc.demote(&a, &Tier::Host).is_err());
    assert_eq!(
        tc.read(&a).unwrap(),
        data(&[1]),
        "the good copy was dropped"
    );
}

#[test]
fn a_damaged_record_is_counted_and_can_be_deleted() {
    let dir = TempDir::new("damaged-record");
    let a = {
        let tc = open(1 << 20, Some((&dir, 1 << 20)));
        let a = put(&tc, "a", &[1]).unwrap();
        tc.persist(&a).unwrap();
        a
    };
    let mut record = std::fs::read(dir.manifest(&a)).unwrap();
    record[40] ^= 0xff;
    std::fs::write(dir.manifest(&a), record).unwrap();
    {
        let tc = open(1 << 20, Some((&dir, 1 << 20)));
        assert_eq!(tc.recover().unwrap().skipped, 1);
        // The record may be repaired, so its blocks are kept.
        assert_eq!(dir.blocks(), 1);
        tc.delete(&a).unwrap();
    }
    assert!(!dir.manifest(&a).exists());
    drop(open(1 << 20, Some((&dir, 1 << 20))));
    assert_eq!(dir.blocks(), 0);
}

#[test]
fn an_object_over_the_budget_keeps_its_blocks() {
    let dir = TempDir::new("over-budget");
    let (a, b);
    {
        let tc = open(1 << 20, Some((&dir, 1 << 20)));
        a = put(&tc, "a", &[1, 2]).unwrap();
        b = put(&tc, "b", &[1, 3]).unwrap();
        tc.persist(&a).unwrap();
        tc.persist(&b).unwrap();
    }
    let left = {
        // The budget holds one of the two, whichever is found first.
        let tc = open(1 << 20, Some((&dir, 2048)));
        assert_eq!(tc.resources().object_count, 1);
        let (loaded, left) = match tc.metadata(&a) {
            Ok(_) => (a, b),
            Err(_) => (b, a),
        };
        tc.delete(&loaded).unwrap();
        left
    };
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    tc.verify(&left).expect("a shared block was deleted");
}

/// A store with the objects a = [1, 2] and b = [1, 3], opened with a budget for
/// one of them. Returns the runtime, the loaded object and the other one, which
/// is registered again.
fn open_with_one_registered_again(dir: &TempDir) -> (TensorCache, ObjectId, ObjectId) {
    {
        let tc = open(1 << 20, Some((dir, 1 << 20)));
        for (key, seeds) in [("a", [1, 2]), ("b", [1, 3])] {
            tc.persist(&put(&tc, key, &seeds).unwrap()).unwrap();
        }
    }
    let tc = open(1 << 20, Some((dir, 2048)));
    let id = |key| Address::new("ns", key, 1).object_id();
    let (loaded, left) = match put(&tc, "a", &[1, 2]) {
        Ok(a) => (id("b"), a),
        Err(_) => (id("a"), put(&tc, "b", &[1, 3]).unwrap()),
    };
    (tc, loaded, left)
}

#[test]
fn a_deleted_object_that_was_registered_again_does_not_return() {
    let dir = TempDir::new("deleted-returns");
    let (tc, _, left) = open_with_one_registered_again(&dir);
    tc.delete(&left).unwrap();
    assert!(tc.metadata(&left).is_err());
    drop(tc);
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    assert!(tc.metadata(&left).is_err(), "the deleted object is back");
    assert_eq!(tc.resources().object_count, 1);
}

#[test]
fn a_second_recovery_keeps_the_blocks_of_an_object_over_the_budget() {
    let dir = TempDir::new("recover-twice");
    let (tc, loaded, left) = open_with_one_registered_again(&dir);
    tc.recover().unwrap();
    tc.delete(&loaded).unwrap();
    drop(tc);
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    tc.verify(&left).expect("a shared block was deleted");
}

#[test]
fn a_record_folder_that_cannot_be_listed_costs_no_blocks() {
    let dir = TempDir::new("no-listing");
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    let a = put(&tc, "a", &[1]).unwrap();
    tc.persist(&a).unwrap();
    let (records, away) = (dir.0.join("manifests"), dir.0.join("away"));
    std::fs::rename(&records, &away).unwrap();
    let report = tc.recover().unwrap();
    std::fs::rename(&away, &records).unwrap();
    assert_eq!(dir.blocks(), 1, "the blocks of stored objects were removed");
    assert_eq!(report.skipped, 1);
    tc.verify(&a).unwrap();
}

#[test]
fn a_store_is_open_in_one_runtime_at_a_time() {
    let dir = TempDir::new("exclusive");
    let first = open(1 << 20, Some((&dir, 1 << 20)));
    let closed = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(300));
            closed.store(true, Ordering::SeqCst);
            drop(first);
        });
        let second = open(1 << 20, Some((&dir, 1 << 20)));
        assert!(closed.load(Ordering::SeqCst), "both had the store open");
        put(&second, "a", &[1]).unwrap();
    });
}

#[test]
fn a_failed_persist_leaves_no_temporary_file() {
    let dir = TempDir::new("temp-files");
    let tc = open(1 << 20, Some((&dir, 1 << 20)));
    let a = put(&tc, "a", &[1]).unwrap();
    std::fs::create_dir_all(dir.manifest(&a).join("inside")).unwrap();
    assert!(tc.persist(&a).is_err());
    assert_eq!(files(&dir.0.join("manifests")), 1);
    assert_eq!(dir.blocks(), 0);
}

#[test]
fn an_impossible_layout_is_refused() {
    // The record of such an object could not be read back after a restart.
    let tc = open(1 << 20, None);
    for strides in [vec![0], vec![1, 1], vec![u64::MAX]] {
        let mut key = compat(1024);
        key.layout = Layout::Strided(strides);
        let refused = tc.register("ns", "a", 1, key, &data(&[1])).unwrap_err();
        assert!(matches!(refused, Error::Geometry(_)), "{refused}");
    }
}

#[test]
fn a_block_length_that_overflows_is_refused() {
    let block = |offset, len| BlockRef {
        content_hash: hash(b""),
        offset,
        len,
        crc: 0,
    };
    // 8 + (2^64 - 8) wraps to 0, where the third block goes on.
    let blocks = [block(0, 8), block(8, u64::MAX - 7), block(0, 16)];
    let result = std::panic::catch_unwind(|| validate_block_list(&blocks, 16));
    assert!(matches!(result, Ok(Err(Error::Geometry(_)))), "{result:?}");
}

// ---------------- authority and framing ----------------

#[test]
fn a_heartbeat_tells_whether_the_node_is_registered() {
    let mut c = Coordinator::new(1);
    let beat = |epoch| Message::Heartbeat {
        node_id: "n1".into(),
        epoch,
    };
    assert!(matches!(c.handle(&beat(1)), Err(Error::NotFound(_))));
    c.handle(&Message::Register {
        node_id: "n1".into(),
        addr: "127.0.0.1:1".into(),
    })
    .unwrap();
    let reply = c.handle(&beat(1)).unwrap();
    assert!(matches!(&reply[..], [Message::Hello { epoch: 1, addr, .. }] if addr == "127.0.0.1:1"));
    c.restart();
    assert!(matches!(c.handle(&beat(1)), Err(Error::Authority(_))));
}

#[test]
fn a_message_over_the_frame_limit_is_not_sent() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client
        .set_write_timeout(Some(std::time::Duration::from_secs(1)))
        .unwrap();
    let (server, _) = listener.accept().unwrap();
    let large = Message::FetchReply {
        object_id: String::new(),
        data: vec![0; MAX_FRAME as usize],
        crc: 0,
    };
    let refused = write_frame(&mut client, &large).unwrap_err();
    assert!(matches!(refused, Error::Protocol(_)), "{refused}");
    // The connection is still usable: nothing was written to it.
    server.set_nonblocking(true).unwrap();
    let peeked = server.peek(&mut [0]);
    assert!(
        matches!(&peeked, Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
        "{peeked:?}"
    );
}
