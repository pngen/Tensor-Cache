//! Tests of the command line and of coordinator and node processes.

use std::io::{BufRead, BufReader, Read};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use tensorcache::compat::CompatKey;
use tensorcache::crc::crc32c;
use tensorcache::geometry::Shape;
use tensorcache::ident::Address;
use tensorcache::protocol::{read_frame, write_frame, Message};

const BIN: &str = env!("CARGO_BIN_EXE_tensorcache");

/// A directory of its own per test, removed at the end.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("tc-processes-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A running coordinator or node, ended with the test.
struct Service {
    child: Child,
    addr: String,
}

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_addr() -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().to_string()
}

/// Start the program on `addr` and wait until it listens. Returns its error
/// output when it ends before that.
fn start_on(dir: &TempDir, addr: &str, args: &[&str]) -> Result<Service, String> {
    let mut child = Command::new(BIN)
        .args(args)
        .args(["--listen", addr])
        .current_dir(&dir.0)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut log = BufReader::new(child.stderr.take().unwrap());
    let mut text = String::new();
    while log.read_line(&mut text).unwrap_or(0) > 0 {
        if text.contains("listening on") || text.contains("serving on") {
            // Keep reading, so that the process can go on writing.
            std::thread::spawn(move || {
                let _ = std::io::copy(&mut log, &mut std::io::sink());
            });
            let addr = addr.to_string();
            return Ok(Service { child, addr });
        }
    }
    let _ = child.wait();
    Err(text)
}

/// Start the program on a free port. Another program may take the port before
/// this one does, so it is tried more than once.
fn start(dir: &TempDir, args: &[&str]) -> Service {
    let mut last = String::new();
    for _ in 0..5 {
        match start_on(dir, &free_addr(), args) {
            Ok(s) => return s,
            Err(e) => last = e,
        }
    }
    panic!("{args:?} does not start: {last}");
}

fn start_node(dir: &TempDir, id: &str, coordinator: &str) -> Service {
    let args = ["node", "--id", id, "--coordinator", coordinator];
    start(dir, &[&args[..], &["--store", id]].concat())
}

fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

fn error_of(out: &Output) -> String {
    assert!(!out.status.success(), "accepted: {out:?}");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn ask(addr: &str, msg: &Message) -> Message {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    write_frame(&mut s, msg).unwrap();
    let (t, payload) = read_frame(&mut s).unwrap().expect("no answer");
    Message::decode(t, &payload).unwrap()
}

fn eventually(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "timed out waiting for {what}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn compat(model: &str) -> Vec<u8> {
    CompatKey {
        shape: Shape::new(vec![16]).unwrap(),
        model: Some(model.into()),
        ..Default::default()
    }
    .encode()
}

fn store_message() -> Message {
    let data: Vec<u8> = (0..64).collect();
    Message::Store {
        namespace: "ns".into(),
        key: "k".into(),
        generation: 1,
        crc: crc32c(&data),
        data,
        compat: compat("m"),
        source: "test".into(),
    }
}

fn lookup(addr: &str, model: &str) -> Message {
    ask(
        addr,
        &Message::Lookup {
            namespace: "ns".into(),
            key: "k".into(),
            generation: 1,
            compat: compat(model),
        },
    )
}

fn is_found(reply: &Message) -> bool {
    match reply {
        Message::LookupResult { found, .. } => *found,
        other => panic!("unexpected {other:?}"),
    }
}

// ---------------- command line ----------------

#[test]
fn incomplete_and_unknown_options_are_refused() {
    let dir = TempDir::new("options");
    let create = [
        "create",
        "--namespace",
        "n",
        "--key",
        "k",
        "--shape",
        "4",
        "--fill",
        "16",
    ];
    for extra in [
        &["--store"][..],
        &["--store", "s", "--capcity", "1"],
        &["--store", "s", "--layout", "diagonal"],
        &["--store", "s", "surplus"],
        &["--store", "--dtype", "f32"],
        &["--store", "s", "--store", "t"],
    ] {
        let e = error_of(&cli(&dir.0, &[&create[..], extra].concat()));
        assert!(e.contains("error: "), "{e}");
    }
    let left = std::fs::read_dir(&dir.0).unwrap().count();
    assert_eq!(left, 0, "a store was created nevertheless");
    let out = cli(&dir.0, &[&create[..], &["--store", "s"]].concat());
    assert!(out.status.success(), "{out:?}");
}

#[test]
fn a_benchmark_without_objects_is_refused() {
    let dir = TempDir::new("bench");
    let e = error_of(&cli(
        &dir.0,
        &["benchmark", "--store", "s", "--objects", "0"],
    ));
    assert!(e.contains("--objects") && !e.contains("panicked"), "{e}");
}

#[test]
fn damaged_objects_are_reported() {
    let dir = TempDir::new("report");
    let out = cli(
        &dir.0,
        &[
            "create",
            "--store",
            "s",
            "--namespace",
            "n",
            "--key",
            "k",
            "--shape",
            "4",
            "--fill",
            "16",
        ],
    );
    assert!(out.status.success(), "{out:?}");
    for entry in std::fs::read_dir(dir.0.join("s").join("manifests"))
        .unwrap()
        .flatten()
    {
        std::fs::write(entry.path(), b"damaged").unwrap();
    }
    let out = cli(&dir.0, &["list", "--store", "s"]);
    assert!(String::from_utf8_lossy(&out.stdout).contains("objects=0"));
    let warning = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(warning.contains("1 stored object"), "{warning}");
}

// ---------------- processes ----------------

#[test]
fn every_coordinator_start_has_a_new_epoch() {
    let dir = TempDir::new("epoch");
    let mut epochs = Vec::new();
    for _ in 0..2 {
        // Started and stopped without a single request.
        drop(start(&dir, &["coordinator", "--snapshot", "snap"]));
        let c = start(&dir, &["coordinator", "--snapshot", "snap"]);
        let register = Message::Register {
            node_id: "n".into(),
            addr: "127.0.0.1:1".into(),
        };
        match ask(&c.addr, &register) {
            Message::Hello { epoch, .. } => epochs.push(epoch),
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(epochs, [2, 4]);
}

#[test]
fn a_change_that_cannot_be_stored_is_refused() {
    let dir = TempDir::new("snapshot");
    let c = start(&dir, &["coordinator", "--snapshot", "snap"]);
    // The snapshot cannot be replaced any more.
    let _ = std::fs::remove_file(dir.0.join("snap"));
    std::fs::create_dir_all(dir.0.join("snap").join("inside")).unwrap();
    let create = Message::Create {
        namespace: "ns".into(),
        key: "k".into(),
        generation: 1,
        byte_len: 64,
        compat: compat("m"),
        node_id: "n".into(),
    };
    let reply = ask(&c.addr, &create);
    assert!(matches!(reply, Message::Error { .. }), "{reply:?}");
    assert!(!is_found(&lookup(&c.addr, "m")));
    // A node passes the refusal on instead of acknowledging the object.
    let node = start_node(&dir, "a", &c.addr);
    let reply = ask(&node.addr, &store_message());
    assert!(matches!(reply, Message::Error { .. }), "{reply:?}");
}

#[test]
fn nodes_register_again_after_a_coordinator_restart() {
    let dir = TempDir::new("reregister");
    let args = ["coordinator", "--snapshot", "snap"];
    let first = start(&dir, &args);
    let addr = first.addr.clone();
    let a = start_node(&dir, "a", &addr);
    let b = start_node(&dir, "b", &addr);
    let reply = ask(&a.addr, &store_message());
    assert!(matches!(reply, Message::StoreAck { .. }), "{reply:?}");
    drop(first);
    let mut second = None;
    eventually("the coordinator to start again", || {
        second = start_on(&dir, &addr, &args).ok();
        second.is_some()
    });
    eventually("the owner to register again", || {
        matches!(
            lookup(&addr, "m"),
            Message::LookupResult { owner_addr: Some(owner), .. } if owner == a.addr
        )
    });
    // The other node can fetch the object again.
    assert!(is_found(&lookup(&b.addr, "m")));
    let reply = ask(
        &b.addr,
        &Message::Fetch {
            object_id: Address::new("ns", "k", 1).object_id().to_hex(),
            compat: compat("m"),
        },
    );
    assert!(matches!(reply, Message::FetchReply { .. }), "{reply:?}");
}

#[test]
fn an_owner_reports_only_what_it_can_serve() {
    let dir = TempDir::new("owner");
    let c = start(&dir, &["coordinator"]);
    let node = start_node(&dir, "a", &c.addr);
    ask(&node.addr, &store_message());
    assert!(is_found(&lookup(&node.addr, "m")));
    // Another compatibility key is not a hit.
    let reply = lookup(&node.addr, "other");
    assert!(matches!(reply, Message::Error { .. }), "{reply:?}");
    // After a restart the node no longer holds the object.
    drop(node);
    let node = start_node(&dir, "a", &c.addr);
    assert!(!is_found(&lookup(&node.addr, "m")), "hit without the data");
    ask(&node.addr, &store_message());
    assert!(is_found(&lookup(&node.addr, "m")));
}

#[test]
fn a_node_that_cannot_listen_is_not_registered() {
    let dir = TempDir::new("no-listen");
    let c = start(&dir, &["coordinator"]);
    let node = start_node(&dir, "a", &c.addr);
    ask(&node.addr, &store_message());
    // A second process with the same id gets no port.
    let blocker = TcpListener::bind("127.0.0.1:0").unwrap();
    let taken = blocker.local_addr().unwrap().to_string();
    let args = ["node", "--id", "a", "--coordinator", &c.addr];
    let args = [&args[..], &["--store", "other"]].concat();
    assert!(start_on(&dir, &taken, &args).is_err());
    drop(blocker);
    match lookup(&c.addr, "m") {
        Message::LookupResult { owner_addr, .. } => {
            assert_eq!(owner_addr.as_deref(), Some(node.addr.as_str()))
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn the_store_of_a_running_node_is_locked() {
    let dir = TempDir::new("locked");
    let c = start(&dir, &["coordinator"]);
    let node = start_node(&dir, "a", &c.addr);
    let e = error_of(&cli(&dir.0, &["list", "--store", "a"]));
    assert!(e.contains("in use by another process"), "{e}");
    drop(node);
    assert!(cli(&dir.0, &["list", "--store", "a"]).status.success());
}

#[test]
fn a_silent_connection_does_not_disturb_others() {
    let dir = TempDir::new("silent");
    let c = start(&dir, &["coordinator"]);
    let mut silent = TcpStream::connect(&c.addr).unwrap();
    assert!(!is_found(&lookup(&c.addr, "m")));
    // An unknown request is answered, and the connection stays usable.
    write_frame(&mut silent, &store_message()).unwrap();
    let (t, payload) = read_frame(&mut silent).unwrap().unwrap();
    let reply = Message::decode(t, &payload).unwrap();
    assert!(matches!(reply, Message::Error { .. }), "{reply:?}");
    drop(c);
    let _ = silent.read(&mut [0]);
}
