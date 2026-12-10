//! The database layer's tests. Those with a second process run this test binary again as the
//! child (`child`, which does nothing unless `SHADERDB_TEST_CHILD` says what to be).
use super::*;
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read as _, Write as _};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vkback-shaderdb-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `len` bytes that follow from `key` alone: a row's content can be checked without a second copy.
fn blob(key: &str, len: usize) -> Vec<u8> {
    let mut b = vec![0u8; len];
    blake3::Hasher::new().update(key.as_bytes()).finalize_xof().fill(&mut b);
    b
}

fn row(key: &str, len: usize) -> Write {
    Write::Shader { hash: key.to_owned(), base: 0, meta: key.as_bytes().to_vec(), spirv: Arc::new(blob(key, len)), dxil: None }
}

/// Every row of the translations database at `path`, each checked to be whole: its keys.
fn whole_rows(path: &Path) -> BTreeSet<String> {
    let db = Db::open(path, Kind::Translations).unwrap();
    assert_eq!(db.integrity().unwrap(), "ok");
    let mut keys = vec![];
    db.interfaces(|hash, _, i| keys.push((hash.to_owned(), i))).unwrap();
    for (key, i) in &keys {
        assert_eq!(i.meta, key.as_bytes(), "{key}: meta");
        let spirv = db.spirv(key, 0).unwrap().unwrap();
        assert_eq!(spirv.len() as u64, i.spirv_len, "{key}: length");
        assert!(spirv == blob(key, spirv.len()), "{key}: content");
    }
    keys.into_iter().map(|(k, _)| k).collect()
}

/// This test binary again, as the child `what` (see `child`).
fn spawn(what: &str) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args(["shaderdb::tests::child", "--exact", "--nocapture", "--test-threads=1"])
        .env("SHADERDB_TEST_CHILD", what)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

/// Reads the child's lines until one has `want` (not at its start: the test harness writes
/// "test <name> ... " before the child's first line).
fn until(out: &mut impl BufRead, want: &str) {
    let mut line = String::new();
    loop {
        line.clear();
        assert!(out.read_line(&mut line).unwrap() > 0, "the child ended before it said {want:?}");
        if line.contains(want) {
            return;
        }
    }
}

const TXN_ROWS: usize = 8;

/// A line for the parent, flushed: standard output is a pipe here, and what the child says must
/// not wait in a buffer for the process to end (the hanging child never ends).
fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}").unwrap();
    out.flush().unwrap();
}

/// The second process of the tests below. `SHADERDB_TEST_CHILD` is `<mode> <path> <id>`:
/// - `write`: 120 transactions of two rows, one of its own and one both children write.
/// - `write-gated`: as `write`, with the second transaction held open until the parent sends a byte.
/// - `commits`: transactions of `TXN_ROWS` rows without end, a line after each commit.
/// - `hang`: one transaction of 13 MB that never commits (more than a connection's page cache,
///   so its pages are in the WAL file when the process dies).
#[test]
fn child() {
    let Ok(what) = std::env::var("SHADERDB_TEST_CHILD") else { return };
    let mut parts = what.split(' ');
    let (mode, path, id) = (parts.next().unwrap(), PathBuf::from(parts.next().unwrap()), parts.next().unwrap());
    let mut db = Db::open(&path, Kind::Translations).unwrap();
    match mode {
        "write" | "write-gated" => {
            for i in 0..120 {
                let rows = [row(&format!("own-{id}-{i}"), 32 << 10), row(&format!("shared-{i}"), 32 << 10)];
                if mode == "write-gated" && i == 1 {
                    let tx = db.c.transaction_with_behavior(TransactionBehavior::Immediate).unwrap();
                    for row in &rows {
                        apply(&tx, row).unwrap();
                    }
                    say("CHILD write in progress");
                    std::io::stdin().read_exact(&mut [0]).unwrap();
                    tx.commit().unwrap();
                } else {
                    db.write(&rows).unwrap();
                }
            }
            say("CHILD done");
        }
        "commits" => {
            for t in 0..=u64::MAX {
                let rows: Vec<Write> = (0..TXN_ROWS).map(|r| row(&format!("txn-{id}-{t}-{r}"), 48 << 10)).collect();
                db.write(&rows).unwrap();
                say(&format!("CHILD committed {t}"));
            }
        }
        "hang" => {
            db.c.execute_batch("BEGIN IMMEDIATE").unwrap();
            for i in 0..200 {
                apply(&db.c, &row(&format!("hang-{i}"), 64 << 10)).unwrap();
            }
            say("CHILD in-txn");
            std::thread::sleep(Duration::from_secs(600));
        }
        other => panic!("child mode {other}"),
    }
}

#[test]
fn rows_round_trip_and_a_second_write_changes_nothing() {
    let d = scratch("rows");
    let mut tr = Db::open(&d.join("db/tr-x.sqlite"), Kind::Translations).unwrap();
    let spirv = Arc::new(blob("s", 4096));
    let shader = Write::Shader { hash: "aa".into(), base: 32, meta: b"{}".to_vec(), spirv: spirv.clone(), dxil: Some(b"dxil".to_vec()) };
    tr.write(&[shader.clone(), Write::RectGs { tool: "t1".into(), vs: "aa".into(), ps: "none".into(), spirv: spirv.clone() }, Write::Dxil { hash: "bb".into(), dxil: b"other".to_vec() }]).unwrap();
    let i = tr.interface("aa", 32).unwrap().unwrap();
    assert_eq!((i.meta, i.spirv_len), (b"{}".to_vec(), 4096));
    assert!(tr.interface("aa", 0).unwrap().is_none(), "the push base is part of the key");
    assert_eq!(tr.spirv("aa", 32).unwrap().as_ref(), Some(&*spirv));
    assert_eq!(tr.dxil("aa").unwrap().as_deref(), Some(&b"dxil"[..]));
    assert_eq!(tr.dxil("bb").unwrap().as_deref(), Some(&b"other"[..]));
    assert_eq!(tr.rect_gs("t1", "aa", "none").unwrap().as_ref(), Some(&*spirv));
    assert!(tr.rect_gs("t2", "aa", "none").unwrap().is_none(), "another build of the tool, another stage");
    assert_eq!((tr.rect_stages("t1").unwrap(), tr.rect_stages("t2").unwrap()), (vec![("aa".to_string(), "none".to_string(), spirv.to_vec())], vec![]));
    // The same key again with other bytes: the first stays (two processes translating one shader
    // write the same bytes; the second is a no-op).
    tr.write(&[Write::Shader { hash: "aa".into(), base: 32, meta: b"other".to_vec(), spirv: Arc::new(vec![1; 8]), dxil: Some(b"x".to_vec()) }]).unwrap();
    assert_eq!((tr.interface("aa", 32).unwrap().unwrap().meta, tr.count("shaders").unwrap(), tr.count("dxil").unwrap()), (b"{}".to_vec(), 1, 2));
    // Forgotten, then written again: the new bytes.
    tr.write(&[Write::ForgetShader { hash: "aa".into(), base: 32 }, Write::ForgetRectGs { tool: "t1".into(), vs: "aa".into(), ps: "none".into() }]).unwrap();
    assert!(tr.interface("aa", 32).unwrap().is_none() && tr.spirv("aa", 32).unwrap().is_none() && tr.rect_gs("t1", "aa", "none").unwrap().is_none());
    tr.write(&[Write::Shader { hash: "aa".into(), base: 32, meta: b"new".to_vec(), spirv: Arc::new(vec![1; 8]), dxil: None }]).unwrap();
    assert_eq!(tr.interface("aa", 32).unwrap().unwrap().meta, b"new");
    assert_eq!((tr.interface("aa", 32).unwrap().unwrap().spirv_len, tr.spirv("aa", 32).unwrap()), (8, Some(vec![1; 8])));
    assert_eq!((tr.count("shaders").unwrap(), tr.count("spirv").unwrap()), (1, 1), "an interface and its code, together or not at all");
    // A transaction is all or nothing: one write the file refuses (a container in a translations
    // database) takes the rows before it along.
    let before = tr.count("shaders").unwrap();
    assert!(tr.write(&[row("lost", 64), Write::Container { stage: "pixel".into(), hash: "cc".into(), code: Arc::new(vec![]) }]).is_err());
    assert_eq!(tr.count("shaders").unwrap(), before);

    let mut src = Db::open(&d.join("source.sqlite"), Kind::Source).unwrap();
    let code = Arc::new(blob("c", 3000));
    src.write(&[
        Write::Container { stage: "pixel".into(), hash: "cc".into(), code: code.clone() },
        Write::State { hash: "dd".into(), blob: b"state".to_vec() },
        Write::Pipeline { key: [1; 16], line: "one".into() },
        Write::Pipeline { key: [2; 16], line: "two".into() },
        Write::Pipeline { key: [1; 16], line: "one again".into() },
        Write::Wanted { stage: "pixel".into(), hash: "cc".into() },
        Write::Wanted { stage: "pixel".into(), hash: "cc".into() },
    ])
    .unwrap();
    assert_eq!(src.container("pixel", "cc").unwrap().as_ref(), Some(&*code));
    assert!(src.container("vertex", "cc").unwrap().is_none());
    assert_eq!(src.containers().unwrap(), [("pixel".to_string(), "cc".to_string(), 3000)]);
    assert_eq!(src.state("dd").unwrap().as_deref(), Some(&b"state"[..]));
    assert_eq!(src.states().unwrap(), [("dd".to_string(), b"state".to_vec())]);
    assert_eq!(src.pipelines().unwrap(), ["one", "two"], "in the order recorded, each once");
    assert_eq!(src.wanted().unwrap(), [("pixel".to_string(), "cc".to_string())]);
    assert_eq!((src.integrity().unwrap(), tr.integrity().unwrap()), ("ok".to_string(), "ok".to_string()));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_file_of_another_kind_or_no_database_is_refused() {
    let d = scratch("kind");
    drop(Db::open(&d.join("source.sqlite"), Kind::Source).unwrap());
    let e = Db::open(&d.join("source.sqlite"), Kind::Translations).err().unwrap();
    assert!(e.contains("not a Translations shader database"), "{e}");
    std::fs::write(d.join("junk.sqlite"), vec![0x5au8; 9000]).unwrap();
    assert!(Db::open(&d.join("junk.sqlite"), Kind::Translations).is_err());
    // No mapped file data, WAL, and the WAL synced at checkpoints only (module text).
    let db = Db::open(&d.join("tr.sqlite"), Kind::Translations).unwrap();
    let pragma = |p: &str| db.c.query_row(&format!("PRAGMA {p}"), [], |r| r.get::<_, rusqlite::types::Value>(0)).unwrap();
    assert_eq!(pragma("mmap_size"), rusqlite::types::Value::Integer(0));
    assert_eq!(pragma("journal_mode"), rusqlite::types::Value::Text("wal".into()));
    assert_eq!(pragma("synchronous"), rusqlite::types::Value::Integer(1));
    let _ = std::fs::remove_dir_all(&d);
}

/// Goal 1: several processes write one file at once (`vk-store warm` beside the running game).
/// Two child processes and this process's writer thread write, with rows in common, while this
/// thread reads: nobody fails, every row is there once and whole.
#[test]
fn two_processes_and_a_writer_thread_write_at_once() {
    let d = scratch("procs");
    let path = d.join("tr.sqlite");
    let reader = Db::open(&path, Kind::Translations).unwrap();
    let mut kids = [spawn(&format!("write-gated {} a", path.display())), spawn(&format!("write {} b", path.display()))];
    let mut child_output = kids.each_mut().map(|kid| BufReader::new(kid.stdout.take().unwrap()));
    let done = Arc::new(AtomicU64::new(0));
    let d2 = done.clone();
    let writer = Writer::start(Some(path.clone()), None, 64 << 20, Box::new(move |_| {
        d2.fetch_add(1, Relaxed);
    }));
    for i in 0..120 {
        assert!(writer.push(row(&format!("own-parent-{i}"), 32 << 10)));
        assert!(writer.push(row(&format!("shared-{i}"), 32 << 10)));
    }
    // Read while child A holds SQLite's write lock. Its first transaction is visible, but the
    // second cannot commit until these queries return and the parent releases it.
    until(&mut child_output[0], "CHILD write in progress");
    assert!(reader.spirv("own-a-0", 0).unwrap().unwrap() == blob("own-a-0", 32 << 10));
    assert!(reader.spirv("own-a-1", 0).unwrap().is_none());
    kids[0].stdin.take().unwrap().write_all(&[1]).unwrap();
    for (kid, out) in kids.iter_mut().zip(&mut child_output) {
        until(out, "CHILD done");
        assert!(kid.wait().unwrap().success());
    }
    assert!(writer.flush(Duration::from_secs(60)));
    assert_eq!((writer.written.load(Relaxed), writer.dropped.load(Relaxed), writer.failed.load(Relaxed), done.load(Relaxed)), (240, 0, 0, 240), "{}", writer.report());
    let keys = whole_rows(&path);
    assert_eq!(keys.len(), 4 * 120, "three writers' own rows and the shared ones, each once");
    for i in 0..120 {
        for k in [format!("own-a-{i}"), format!("own-b-{i}"), format!("own-parent-{i}"), format!("shared-{i}")] {
            assert!(keys.contains(&k), "{k} missing");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Goal 1: a crash in mid-write never corrupts the file. A process is killed inside a 13 MB
/// transaction whose pages are in the WAL already, then others are killed at arbitrary moments
/// between and inside commits. Each time the file opens, SQLite's integrity check passes, every
/// transaction that was acknowledged is there, no transaction is there in part, every row is
/// whole, and the file takes writes again.
#[test]
fn a_writer_killed_in_mid_transaction_leaves_the_file_whole() {
    let d = scratch("crash");
    let path = d.join("tr.sqlite");
    let mut db = Db::open(&path, Kind::Translations).unwrap();
    let first: Vec<Write> = (0..10).map(|i| row(&format!("before-{i}"), 48 << 10)).collect();
    db.write(&first).unwrap();
    drop(db);
    // Killed inside a transaction.
    let mut kid = spawn(&format!("hang {} h", path.display()));
    until(&mut BufReader::new(kid.stdout.take().unwrap()), "CHILD in-txn");
    let wal = std::fs::metadata(path.with_extension("sqlite-wal")).map_or(0, |m| m.len());
    assert!(wal > 4 << 20, "the open transaction's pages were to be in the WAL file ({wal} bytes)");
    kid.kill().unwrap();
    kid.wait().unwrap();
    let keys = whole_rows(&path);
    assert_eq!(keys.len(), 10, "only what was committed: {keys:?}");
    assert!(keys.iter().all(|k| k.starts_with("before-")));
    let mut db = Db::open(&path, Kind::Translations).unwrap();
    db.write(&[row("after-0", 48 << 10)]).unwrap();
    drop(db);
    // Killed at arbitrary moments while committing without pause.
    let mut expect = 11;
    for round in 0..6u64 {
        let id = format!("r{round}");
        let mut kid = spawn(&format!("commits {} {id}", path.display()));
        let mut out = BufReader::new(kid.stdout.take().unwrap());
        // It has acknowledged transactions 0..=2+round when this line comes.
        until(&mut out, &format!("CHILD committed {}", 2 + round));
        std::thread::sleep(Duration::from_micros(700 * round * round));
        kid.kill().unwrap();
        kid.wait().unwrap();
        let keys = whole_rows(&path);
        // Which transactions of this child are there: each whole (all its rows) or not at all,
        // without a gap, and at least those it had acknowledged.
        let mut txns = 0;
        while keys.contains(&format!("txn-{id}-{txns}-0")) {
            txns += 1;
        }
        assert!(txns >= 3 + round as usize, "round {round}: {txns} transactions there, {} were acknowledged", 3 + round);
        let of_child = keys.iter().filter(|k| k.starts_with(&format!("txn-{id}-"))).count();
        assert_eq!(of_child, txns * TXN_ROWS, "round {round}: a transaction is there in part");
        expect += of_child;
        assert_eq!(keys.len(), expect, "round {round}: rows of earlier rounds changed");
    }
    // And it still takes writes.
    let mut db = Db::open(&path, Kind::Translations).unwrap();
    db.write(&[row("after-1", 48 << 10)]).unwrap();
    assert_eq!(whole_rows(&path).len(), expect + 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// Hard rule: a producer never waits for the disk. While another process holds the write lock the
/// writer thread is stuck; `push` returns at once all the same, and what does not fit in the
/// queue is dropped and counted, not waited for.
#[test]
fn a_writer_that_is_behind_drops_and_counts_and_never_holds_a_producer() {
    let d = scratch("behind");
    let path = d.join("tr.sqlite");
    let holder = Db::open(&path, Kind::Translations).unwrap();
    holder.c.execute_batch("BEGIN IMMEDIATE").unwrap();
    let done = Arc::new(AtomicU64::new(0));
    let d2 = done.clone();
    let writer = Writer::start(Some(path.clone()), None, 1 << 20, Box::new(move |_| {
        d2.fetch_add(1, Relaxed);
    }));
    let t0 = Instant::now();
    let taken = (0..200).filter(|i| writer.push(row(&format!("k{i}"), 100 << 10))).count() as u64;
    let pushing = t0.elapsed();
    assert!(pushing < Duration::from_secs(2), "200 pushes took {pushing:?} while the file was locked");
    assert!((1..200).contains(&taken), "{taken} of 200 taken with a 1 MB queue");
    assert_eq!(writer.dropped.load(Relaxed), 200 - taken);
    assert_eq!(writer.written.load(Relaxed), 0, "nothing can be written while the lock is held");
    assert!(writer.report().contains(&format!("{} dropped", 200 - taken)), "{}", writer.report());
    // The lock goes: what was taken is written, and reported as done.
    holder.c.execute_batch("ROLLBACK").unwrap();
    assert!(writer.flush(Duration::from_secs(60)));
    assert_eq!((writer.written.load(Relaxed), writer.failed.load(Relaxed), done.load(Relaxed)), (taken, 0, taken), "{}", writer.report());
    assert_eq!(whole_rows(&path).len() as u64, taken);
    // A write of a kind the run has no database for is lost and counted, not a panic.
    assert!(writer.push(Write::Wanted { stage: "pixel".into(), hash: "cc".into() }));
    assert!(writer.flush(Duration::from_secs(60)));
    assert_eq!(writer.failed.load(Relaxed), 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// Each thread has a connection of its own to a file (`with`), opened once.
#[test]
fn a_thread_keeps_its_connection() {
    let d = scratch("with");
    let path = d.join("tr.sqlite");
    with(&path, Kind::Translations, |db| db.write(&[row("a", 64)])).unwrap();
    let n = with(&path, Kind::Translations, |db| db.count("shaders")).unwrap();
    assert_eq!(n, 1);
    assert_eq!(CONNS.with(|c| c.borrow().iter().filter(|db| db.path == path).count()), 1);
    let p2 = path.clone();
    std::thread::spawn(move || {
        assert_eq!(with(&p2, Kind::Translations, |db| db.count("shaders")).unwrap(), 1);
        assert_eq!(CONNS.with(|c| c.borrow().len()), 1);
    })
    .join()
    .unwrap();
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn readonly_reads_wal_without_creating_or_modifying_files() {
    let d = scratch("readonly");
    let missing = d.join("absent/source.sqlite");
    assert!(with_readonly(&missing, Kind::Source, |db| db.containers()).is_err());
    assert!(!missing.exists() && !d.join("absent").exists());

    let path = d.join("source.sqlite");
    // Keep `writer` open so committed frames stay in `-wal` without checkpointing.
    let mut writer = Db::open(&path, Kind::Source).unwrap();
    let code = Arc::new(blob("ro-c", 4096));
    writer
        .write(&[
            Write::Container { stage: "compute".into(), hash: "0123456789abcdef0123456789abcdef".into(), code: code.clone() },
            Write::State { hash: "fedcba9876543210fedcba9876543210".into(), blob: b"state-ro".to_vec() },
        ])
        .unwrap();
    let wal_path = path.with_extension("sqlite-wal");
    let wal_before = std::fs::read(&wal_path).unwrap();
    assert!(!wal_before.is_empty(), "committed frames should sit in -wal while writer is open");
    let db_before = std::fs::read(&path).unwrap();

    // Wrong kind is refused.
    assert!(with_readonly(&path, Kind::Translations, |db| db.count("shaders")).is_err());

    // Read-only reads the uncheckpointed WAL data without modifying `.sqlite` or `-wal`.
    let got = with_readonly(&path, Kind::Source, |db| db.container("compute", "0123456789abcdef0123456789abcdef")).unwrap();
    assert_eq!(got.as_ref(), Some(&*code));
    let got_state = with_readonly(&path, Kind::Source, |db| db.state("fedcba9876543210fedcba9876543210")).unwrap();
    assert_eq!(got_state.as_deref(), Some(&b"state-ro"[..]));
    assert!(RO_CONNS.with(|c| c.borrow().iter().any(|(db, _, _, _)| db.path == path)));

    // Attempting a write through a read-only connection fails cleanly.
    let mut ro = Db::open_readonly(&path, Kind::Source).unwrap();
    assert!(ro.write(&[Write::Wanted { stage: "compute".into(), hash: "aaaa".into() }]).is_err());
    drop(ro);

    assert_eq!(std::fs::read(&path).unwrap(), db_before);
    assert_eq!(std::fs::read(&wal_path).unwrap(), wal_before);
    drop(writer);
    let _ = std::fs::remove_dir_all(&d);
}
