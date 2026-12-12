//! The shader databases: SQLite files in place of one file per shader (user decision 2026-11-28:
//! the scratch dir held about 20 million files, most of them hard links of run folders into the shader
//! store, ~12,000 per run; deletes and backups crawled, and the store itself was a file per
//! shader too).
//!
//! Two kinds of file, both in the shader store (`shaderstore::dir`):
//! - `source.sqlite` ([`Kind::Source`]): what the title gave, independent of any translator: the
//!   console shader containers, the pipeline state blobs, the recorded pipelines and the list of
//!   shaders older runs translated. One file, because nothing in it depends on a build: a second
//!   translator key must not hold a second copy (rule 3), and a translator's database can be
//!   deleted without losing what only a game run can bring back.
//! - `db/<folder>.sqlite` ([`Kind::Translations`]), one per translator key (`shader::cache_folder`,
//!   audit A24: the translator's fingerprint keys everything in it): each shader's meta and
//!   SPIR-V, the DXIL kept for the rectangle geometry stage, and those stages. Derived data: a
//!   deleted file is translated again. Old keys' files are removed by [`prune`].
//!
//! **Several processes at once** (`vk-store warm` beside a running game, two games): every
//! connection is in WAL mode, so readers never wait for a writer and see whole transactions only;
//! writers take turns (`BEGIN IMMEDIATE`, [`BUSY`] of patience). Rows are added with `INSERT OR
//! IGNORE`: two processes that translate one shader write the same bytes, the second is a no-op.
//!
//! **A crash never corrupts a file.** A write is one transaction; a process killed inside it leaves
//! frames in the `-wal` file that no commit record covers, and the next reader ignores them (the
//! tests kill a writer inside a transaction and between commits). `synchronous=NORMAL`: the WAL is
//! synced at checkpoints, so a power cut can lose the last transactions, never the file.
//!
//! **No mapped file data** (hard rule, user 2026-11-28: no file IO may block a game or renderer
//! thread, and a page fault on a mapped file is a disk read on whatever thread touches the page):
//! `mmap_size=0`, every page is read with `pread` on the thread that asked. The one mapping SQLite
//! keeps is the WAL index (`-shm`, 32 KiB per ~4,000 WAL frames, never synced), touched only by
//! threads that use a connection.
//!
//! **Which thread touches a database** (live; the renderer and the game's threads never do):
//! - `vkback-xlate<i>` (xlate.rs, the translation jobs): every lookup of a translation's
//!   interface, the start read (all interfaces, the store's pipelines and container list), the
//!   container and DXIL reads a translation needs, the rectangle geometry stages.
//! - `vkback-pipe<i>` (pipejob.rs, the pipeline makers): the SPIR-V of the stages of the pipeline
//!   they make (`shader::Tools::code`), where they read the cache file before. Not on the
//!   translation threads: a maker would wait behind translations of 0.1-1 s each, and SPIR-V read
//!   ahead for queued pipelines would sit in memory (about 600 MB for a whole store).
//! - `vkback-shaderdb` ([`Writer`]): every write. The others hand it a [`Write`] and go on; when
//!   it falls behind, a write is dropped and counted ([`Writer::push`]), never waited for.
//! - `vk-store` (its own process): reads and writes on its own threads.
//!
//! A connection belongs to one thread ([`with`], thread-local), so no lock is held across a read.

pub mod prune;

use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

/// How long a statement waits for another process's write lock before it fails.
pub const BUSY: Duration = Duration::from_secs(10);

/// The name of the translator-independent database in the store's folder.
pub const SOURCE_FILE: &str = "source.sqlite";

/// The translations database of translator key `folder` (`shader::cache_folder`) under `base`
/// (`<store>/db`).
pub fn tr_path(base: &Path, folder: &str) -> PathBuf {
    base.join(format!("{folder}.sqlite"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Source,
    Translations,
}

impl Kind {
    /// SQLite's `application_id` of the file: a database of the other kind (or someone else's) is
    /// refused instead of filled with tables it should not have.
    fn app(self) -> i64 {
        match self {
            Kind::Source => 0x5643_5352,       // "VCSR"
            Kind::Translations => 0x5643_5452, // "VCTR"
        }
    }

    /// The tables. A change of shape raises [`VERSION`].
    fn schema(self) -> &'static str {
        match self {
            // `containers` lists them (with the length the shader table wants), `container_code`
            // holds the bytes: see `Interface` for why what is listed and what is large are apart.
            // `pipelines`: `key` is `shaderstore::Entry::key`, `line` its JSON line; read in the
            // order they were recorded (rowid). `wanted`: shaders to translate that no recorded
            // pipeline names (`vk-store seed`).
            Kind::Source => {
                "CREATE TABLE IF NOT EXISTS containers (stage TEXT NOT NULL, hash TEXT NOT NULL, len INTEGER NOT NULL, PRIMARY KEY (stage, hash)) WITHOUT ROWID;
                 CREATE TABLE IF NOT EXISTS container_code (stage TEXT NOT NULL, hash TEXT NOT NULL, code BLOB NOT NULL, PRIMARY KEY (stage, hash));
                 CREATE TABLE IF NOT EXISTS states (hash TEXT NOT NULL PRIMARY KEY, blob BLOB NOT NULL);
                 CREATE TABLE IF NOT EXISTS pipelines (key BLOB NOT NULL PRIMARY KEY, line TEXT NOT NULL);
                 CREATE TABLE IF NOT EXISTS wanted (stage TEXT NOT NULL, hash TEXT NOT NULL, PRIMARY KEY (stage, hash));"
            }
            // `shaders`: a translation's interface (`Interface`); `base` is the stage's push block
            // base (`shader::push_base_of`). `spirv`: its code, written in the same transaction.
            // `dxil` in a table of its own: only the rectangle geometry stage reads it.
            Kind::Translations => {
                "CREATE TABLE IF NOT EXISTS shaders (hash TEXT NOT NULL, base INTEGER NOT NULL, meta BLOB NOT NULL, spirv_len INTEGER NOT NULL, PRIMARY KEY (hash, base)) WITHOUT ROWID;
                 CREATE TABLE IF NOT EXISTS spirv (hash TEXT NOT NULL, base INTEGER NOT NULL, code BLOB NOT NULL, PRIMARY KEY (hash, base));
                 CREATE TABLE IF NOT EXISTS dxil (hash TEXT NOT NULL PRIMARY KEY, dxil BLOB NOT NULL);
                 CREATE TABLE IF NOT EXISTS rectgs (tool TEXT NOT NULL, vs TEXT NOT NULL, ps TEXT NOT NULL, spirv BLOB NOT NULL, PRIMARY KEY (tool, vs, ps));"
            }
        }
    }
}

/// The schema's version (`user_version`). A file of another version is refused with a message
/// that says what to do; nothing reads tables of a shape it does not know.
const VERSION: i64 = 1;

/// One change to a database. `Arc` for what a producer also keeps in memory until it is written
/// (`shader::Mem`).
#[derive(Clone, Debug)]
pub enum Write {
    Shader { hash: String, base: u32, meta: Vec<u8>, spirv: Arc<Vec<u8>>, dxil: Option<Vec<u8>> },
    Dxil { hash: String, dxil: Vec<u8> },
    RectGs { tool: String, vs: String, ps: String, spirv: Arc<Vec<u8>> },
    /// An entry found unusable: removed, so it is made again.
    ForgetShader { hash: String, base: u32 },
    ForgetRectGs { tool: String, vs: String, ps: String },
    Container { stage: String, hash: String, code: Arc<Vec<u8>> },
    State { hash: String, blob: Vec<u8> },
    Pipeline { key: [u8; 16], line: String },
    Wanted { stage: String, hash: String },
}

impl Write {
    /// Which database it goes to.
    pub fn kind(&self) -> Kind {
        match self {
            Write::Container { .. } | Write::State { .. } | Write::Pipeline { .. } | Write::Wanted { .. } => Kind::Source,
            _ => Kind::Translations,
        }
    }

    /// Its size for the writer's queue limit.
    fn bytes(&self) -> usize {
        64 + match self {
            Write::Shader { meta, spirv, dxil, .. } => meta.len() + spirv.len() + dxil.as_ref().map_or(0, Vec::len),
            Write::Dxil { dxil, .. } => dxil.len(),
            Write::RectGs { spirv, .. } => spirv.len(),
            Write::Container { code, .. } => code.len(),
            Write::State { blob, .. } => blob.len(),
            Write::Pipeline { line, .. } => line.len(),
            Write::ForgetShader { .. } | Write::ForgetRectGs { .. } | Write::Wanted { .. } => 0,
        }
    }

    /// The part of [`Write::bytes`] whose `Arc` a live run's `shader::Mem` also holds while the
    /// write waits (`Mem::containers` for a container, `Mem::code` for a translation's SPIR-V): the
    /// footprint counts those bytes there, not twice (#275).
    fn shared_bytes(&self) -> usize {
        match self {
            Write::Shader { spirv, .. } => spirv.len(),
            Write::Container { code, .. } => code.len(),
            _ => 0,
        }
    }
}

/// A translation's interface row: the meta and the SPIR-V's length. Nothing of the SPIR-V is
/// read for it, on purpose. As with the cache files before (shader.rs `Look::Size` until
/// 2026-11-28: reading a file's first word cost 0.8 ms a lookup), the content is checked where
/// it is read, by the maker (`shader::Tools::code`).
///
/// The interfaces are a table of their own (`shaders`, 1.5 MB for 3,819 shaders) beside the
/// SPIR-V (`spirv`, 693 MB), and likewise the containers' list beside their bytes: the run's start
/// read lists both tables, and a table with large values in its rows has its rows spread over
/// the whole file. Measured with one table each on a cold page cache (shader-db, coldread.py):
/// the interface scan read 15 MB, the container list 190 MB (all of it; `length()` spares the
/// copy of a value, not the disk reads around its row), 0.3 MB and 1.3 MB when only the keys were
/// asked. One run's start read took 19 s on a busy disk with them (d2), not on the renderer but
/// ahead of every shader lookup. (`substr(blob, 1, 4)` is worse still: it loads the whole value.)
pub struct Interface {
    pub meta: Vec<u8>,
    pub spirv_len: u64,
}

fn said(path: &Path) -> impl Fn(rusqlite::Error) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

/// A connection to one database file. One thread's; see [`with`].
pub struct Db {
    c: Connection,
    path: PathBuf,
}

impl Db {
    /// Opens (and makes) the database at `path`: WAL mode, no mapped data, the tables of `kind`.
    pub fn open(path: &Path, kind: Kind) -> Result<Db, String> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        // NO_MUTEX: the connection is used by the thread that opened it only.
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut c = Connection::open_with_flags(path, flags).map_err(said(path))?;
        c.busy_timeout(BUSY).map_err(said(path))?;
        c.execute_batch("PRAGMA mmap_size=0;").map_err(said(path))?;
        // Switching a new file to WAL takes a lock the busy handler does not always wait for when
        // two processes make the file at once: tried again for a moment.
        let mut mode = String::new();
        for attempt in 0..50 {
            match c.query_row("PRAGMA journal_mode=WAL", [], |r| r.get::<_, String>(0)) {
                Ok(m) => {
                    mode = m;
                    break;
                }
                Err(e) if attempt == 49 => return Err(said(path)(e)),
                Err(_) => std::thread::sleep(Duration::from_millis(20)),
            }
        }
        if mode != "wal" {
            return Err(format!("{}: journal mode {mode}, not WAL (a file system without shared memory files?)", path.display()));
        }
        // The WAL is checkpointed into the file every ~8 MB of writes and cut back to 64 MB at most.
        c.execute_batch("PRAGMA synchronous=NORMAL; PRAGMA wal_autocheckpoint=2000; PRAGMA journal_size_limit=67108864;").map_err(said(path))?;
        let ids = |c: &Connection| -> rusqlite::Result<(i64, i64)> { Ok((c.query_row("PRAGMA application_id", [], |r| r.get(0))?, c.query_row("PRAGMA user_version", [], |r| r.get(0))?)) };
        if ids(&c).map_err(said(path))? == (0, 0) {
            // A new file. Under the write lock, so two processes making it do so in turn.
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate).map_err(said(path))?;
            if ids(&tx).map_err(said(path))? == (0, 0) {
                tx.execute_batch(kind.schema()).map_err(said(path))?;
                tx.execute_batch(&format!("PRAGMA application_id={}; PRAGMA user_version={VERSION};", kind.app())).map_err(said(path))?;
            }
            tx.commit().map_err(said(path))?;
        }
        let (app, version) = ids(&c).map_err(said(path))?;
        if app != kind.app() || version != VERSION {
            return Err(format!(
                "{}: not a {kind:?} shader database of version {VERSION} (application id {app:#x}, version {version}); made by another build: move it away{}",
                path.display(),
                if kind == Kind::Translations { " (derived data, it is translated again)" } else { " (and import it with that build's tools)" }
            ));
        }
        Ok(Db { c, path: path.to_owned() })
    }

    /// Opens an existing database at `path` read-only (`SQLITE_OPEN_READ_ONLY | SQLITE_OPEN_NO_MUTEX`):
    /// never creates files, switches journal modes, or writes to the database or WAL. On a WAL
    /// database with an uncheckpointed `-wal`, SQLite still reads committed WAL frames when `-shm`
    /// is accessible.
    pub fn open_readonly(path: &Path, kind: Kind) -> Result<Db, String> {
        if !path.is_file() {
            return Err(format!("{}: not found", path.display()));
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let c = Connection::open_with_flags(path, flags).map_err(said(path))?;
        c.busy_timeout(BUSY).map_err(said(path))?;
        c.execute_batch("PRAGMA mmap_size=0; PRAGMA query_only=ON;").map_err(said(path))?;
        let (app, version): (i64, i64) = (
            c.query_row("PRAGMA application_id", [], |r| r.get(0)).map_err(said(path))?,
            c.query_row("PRAGMA user_version", [], |r| r.get(0)).map_err(said(path))?,
        );
        if app != kind.app() || version != VERSION {
            return Err(format!(
                "{}: not a {kind:?} shader database of version {VERSION} (application id {app:#x}, version {version})",
                path.display(),
            ));
        }
        Ok(Db { c, path: path.to_owned() })
    }

    fn e(&self) -> impl Fn(rusqlite::Error) -> String + '_ {
        said(&self.path)
    }

    /// A translation's interface row.
    pub fn interface(&self, hash: &str, base: u32) -> Result<Option<Interface>, String> {
        let mut st = self.c.prepare_cached("SELECT meta, spirv_len FROM shaders WHERE hash = ?1 AND base = ?2").map_err(self.e())?;
        st.query_row(params![hash, base], |r| Ok(Interface { meta: r.get(0)?, spirv_len: r.get::<_, i64>(1)? as u64 })).optional().map_err(self.e())
    }

    /// Every translation's interface row: `f(hash, base, row)`.
    pub fn interfaces(&self, mut f: impl FnMut(&str, u32, Interface)) -> Result<(), String> {
        let mut st = self.c.prepare("SELECT hash, base, meta, spirv_len FROM shaders").map_err(self.e())?;
        let mut rows = st.query([]).map_err(self.e())?;
        while let Some(r) = rows.next().map_err(self.e())? {
            let hash: String = r.get(0).map_err(self.e())?;
            let row = Interface { meta: r.get(2).map_err(self.e())?, spirv_len: r.get::<_, i64>(3).map_err(self.e())? as u64 };
            f(&hash, r.get(1).map_err(self.e())?, row);
        }
        Ok(())
    }

    fn blob(&self, sql: &str, p: impl rusqlite::Params) -> Result<Option<Vec<u8>>, String> {
        self.c.prepare_cached(sql).map_err(self.e())?.query_row(p, |r| r.get(0)).optional().map_err(self.e())
    }

    /// A translation's SPIR-V.
    pub fn spirv(&self, hash: &str, base: u32) -> Result<Option<Vec<u8>>, String> {
        self.blob("SELECT code FROM spirv WHERE hash = ?1 AND base = ?2", params![hash, base])
    }

    pub fn dxil(&self, hash: &str) -> Result<Option<Vec<u8>>, String> {
        self.blob("SELECT dxil FROM dxil WHERE hash = ?1", params![hash])
    }

    /// The rectangle geometry stage `tool` made of vertex shader `vs` and pixel shader `ps`.
    pub fn rect_gs(&self, tool: &str, vs: &str, ps: &str) -> Result<Option<Vec<u8>>, String> {
        self.blob("SELECT spirv FROM rectgs WHERE tool = ?1 AND vs = ?2 AND ps = ?3", params![tool, vs, ps])
    }

    /// Every rectangle geometry stage `tool` made: (vs, ps, SPIR-V). They are small (~1.1 MB for
    /// 259 stages).
    pub fn rect_stages(&self, tool: &str) -> Result<Vec<(String, String, Vec<u8>)>, String> {
        let mut st = self.c.prepare("SELECT vs, ps, spirv FROM rectgs WHERE tool = ?1").map_err(self.e())?;
        let rows = st.query_map(params![tool], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).map_err(self.e())?;
        rows.collect::<Result<_, _>>().map_err(self.e())
    }

    pub fn container(&self, stage: &str, hash: &str) -> Result<Option<Vec<u8>>, String> {
        self.blob("SELECT code FROM container_code WHERE stage = ?1 AND hash = ?2", params![stage, hash])
    }

    pub fn state(&self, hash: &str) -> Result<Option<Vec<u8>>, String> {
        self.blob("SELECT blob FROM states WHERE hash = ?1", params![hash])
    }

    /// (stage, hash, length) of every container (from the list: no container is read).
    pub fn containers(&self) -> Result<Vec<(String, String, u32)>, String> {
        let mut st = self.c.prepare("SELECT stage, hash, len FROM containers").map_err(self.e())?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, i64>(2)? as u32))).map_err(self.e())?;
        rows.collect::<Result<_, _>>().map_err(self.e())
    }

    /// Every state blob with its hash (they are small: 16 MB for 21,731; one pass over the
    /// table is cheaper than a lookup per recorded pipeline).
    pub fn states(&self) -> Result<Vec<(String, Vec<u8>)>, String> {
        let mut st = self.c.prepare("SELECT hash, blob FROM states").map_err(self.e())?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).map_err(self.e())?;
        rows.collect::<Result<_, _>>().map_err(self.e())
    }

    /// The recorded pipelines' lines, oldest first.
    pub fn pipelines(&self) -> Result<Vec<String>, String> {
        let mut st = self.c.prepare("SELECT line FROM pipelines ORDER BY rowid").map_err(self.e())?;
        let rows = st.query_map([], |r| r.get(0)).map_err(self.e())?;
        rows.collect::<Result<_, _>>().map_err(self.e())
    }

    /// (stage, hash) of the `wanted` list.
    pub fn wanted(&self) -> Result<Vec<(String, String)>, String> {
        let mut st = self.c.prepare("SELECT stage, hash FROM wanted ORDER BY rowid").map_err(self.e())?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).map_err(self.e())?;
        rows.collect::<Result<_, _>>().map_err(self.e())
    }

    /// Rows of `table` (for reports and tests).
    pub fn count(&self, table: &str) -> Result<u64, String> {
        self.c.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get::<_, i64>(0)).map(|n| n as u64).map_err(self.e())
    }

    /// SQLite's own check of the whole file: "ok", or what is wrong.
    pub fn integrity(&self) -> Result<String, String> {
        self.c.query_row("PRAGMA integrity_check", [], |r| r.get(0)).map_err(self.e())
    }

    /// Applies `batch` (writes of this database's kind) as one transaction: all of it or nothing.
    pub fn write<'a>(&mut self, batch: impl IntoIterator<Item = &'a Write>) -> Result<(), String> {
        let path = self.path.clone();
        let tx = self.c.transaction_with_behavior(TransactionBehavior::Immediate).map_err(said(&path))?;
        for w in batch {
            apply(&tx, w).map_err(said(&path))?;
        }
        tx.commit().map_err(said(&path))
    }
}

fn apply(c: &Connection, w: &Write) -> rusqlite::Result<()> {
    macro_rules! run {
        ($sql:literal, $($p:expr),+) => {
            c.prepare_cached($sql)?.execute(params![$($p),+]).map(|_| ())
        };
    }
    match w {
        Write::Shader { hash, base, meta, spirv, dxil } => {
            run!("INSERT OR IGNORE INTO shaders (hash, base, meta, spirv_len) VALUES (?1, ?2, ?3, ?4)", hash, base, meta, spirv.len() as i64)?;
            run!("INSERT OR IGNORE INTO spirv (hash, base, code) VALUES (?1, ?2, ?3)", hash, base, &**spirv)?;
            match dxil {
                Some(d) => run!("INSERT OR IGNORE INTO dxil (hash, dxil) VALUES (?1, ?2)", hash, d),
                None => Ok(()),
            }
        }
        Write::Dxil { hash, dxil } => run!("INSERT OR IGNORE INTO dxil (hash, dxil) VALUES (?1, ?2)", hash, dxil),
        Write::RectGs { tool, vs, ps, spirv } => run!("INSERT OR IGNORE INTO rectgs (tool, vs, ps, spirv) VALUES (?1, ?2, ?3, ?4)", tool, vs, ps, &**spirv),
        Write::ForgetShader { hash, base } => {
            run!("DELETE FROM shaders WHERE hash = ?1 AND base = ?2", hash, base)?;
            run!("DELETE FROM spirv WHERE hash = ?1 AND base = ?2", hash, base)
        }
        Write::ForgetRectGs { tool, vs, ps } => run!("DELETE FROM rectgs WHERE tool = ?1 AND vs = ?2 AND ps = ?3", tool, vs, ps),
        Write::Container { stage, hash, code } => {
            run!("INSERT OR IGNORE INTO containers (stage, hash, len) VALUES (?1, ?2, ?3)", stage, hash, code.len() as i64)?;
            run!("INSERT OR IGNORE INTO container_code (stage, hash, code) VALUES (?1, ?2, ?3)", stage, hash, &**code)
        }
        Write::State { hash, blob } => run!("INSERT OR IGNORE INTO states (hash, blob) VALUES (?1, ?2)", hash, blob),
        Write::Pipeline { key, line } => run!("INSERT OR IGNORE INTO pipelines (key, line) VALUES (?1, ?2)", key.as_slice(), line),
        Write::Wanted { stage, hash } => run!("INSERT OR IGNORE INTO wanted (stage, hash) VALUES (?1, ?2)", stage, hash),
    }
}

thread_local! {
    /// This thread's connections, by file.
    static CONNS: RefCell<Vec<Db>> = const { RefCell::new(Vec::new()) };
    /// Separate read-only connections for legacy stores (never shared with read-write `CONNS`).
    static RO_CONNS: RefCell<Vec<(Db, Kind, u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn file_id(path: &Path) -> Result<(u64, u64), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok((m.dev(), m.ino()))
    }
    #[cfg(not(unix))]
    {
        if !path.is_file() {
            return Err(format!("{}: not found", path.display()));
        }
        Ok((0, 0))
    }
}

/// Runs `f` with this thread's connection to the database at `path`, opened at the first call.
/// The caller's thread does the file IO: never the renderer's (module text).
pub fn with<R>(path: &Path, kind: Kind, f: impl FnOnce(&mut Db) -> Result<R, String>) -> Result<R, String> {
    CONNS.with(|cell| {
        let mut conns = cell.borrow_mut();
        let i = match conns.iter().position(|d| d.path == path) {
            Some(i) => i,
            None => {
                conns.push(Db::open(path, kind)?);
                conns.len() - 1
            }
        };
        f(&mut conns[i])
    })
}

/// Runs `f` with a read-only thread-local connection (`SQLITE_OPEN_READ_ONLY | SQLITE_OPEN_NO_MUTEX`)
/// to an existing database at `path`, verifying `application_id` and `user_version` match `kind`.
pub fn with_readonly<T>(path: &Path, kind: Kind, f: impl FnOnce(&Db) -> Result<T, String>) -> Result<T, String> {
    let (dev, ino) = file_id(path)?;
    RO_CONNS.with(|cell| {
        let cached = cell.borrow().iter().position(|(d, k, d_id, i_id)| d.path == path && *k == kind && *d_id == dev && *i_id == ino);
        let i = match cached {
            Some(i) => i,
            None => {
                let db = Db::open_readonly(path, kind)?;
                let mut conns = cell.borrow_mut();
                match conns.iter().position(|(d, k, _, _)| d.path == path && *k == kind) {
                    Some(i) => {
                        conns[i] = (db, kind, dev, ino);
                        i
                    }
                    None => {
                        conns.push((db, kind, dev, ino));
                        conns.len() - 1
                    }
                }
            }
        };
        let conns = cell.borrow();
        f(&conns[i].0)
    })
}

/// Writes of one transaction at most, in bytes: a write waits at most for this much of others.
const BATCH_BYTES: usize = 16 << 20;

struct Queue {
    items: VecDeque<Write>,
    bytes: usize,
    /// Of `bytes`, the payloads `shader::Mem` holds as well (`Write::shared_bytes`, #275).
    shared: usize,
    /// The thread has a batch in hand.
    writing: bool,
}

/// The thread that writes (`vkback-shaderdb`). Producers [`push`](Writer::push) and go on.
pub struct Writer {
    q: Mutex<Queue>,
    wake: Condvar,
    idle: Condvar,
    limit: usize,
    /// Writes taken, written, dropped because the queue was full, lost to an error.
    pub pushed: AtomicU64,
    pub written: AtomicU64,
    pub dropped: AtomicU64,
    pub failed: AtomicU64,
    first_error: OnceLock<String>,
}

impl Writer {
    /// Starts the thread. `tr` and `source`: the two files (`None`: writes of that kind are not
    /// taken). `limit`: bytes that may wait. `done(write)` runs on the thread after the
    /// transaction with `write` is committed.
    pub fn start(tr: Option<PathBuf>, source: Option<PathBuf>, limit: usize, done: Box<dyn Fn(&Write) + Send>) -> Arc<Writer> {
        let w = Arc::new(Writer {
            q: Mutex::new(Queue { items: VecDeque::new(), bytes: 0, shared: 0, writing: false }),
            wake: Condvar::new(),
            idle: Condvar::new(),
            limit,
            pushed: AtomicU64::new(0),
            written: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            first_error: OnceLock::new(),
        });
        let w2 = w.clone();
        let spawned = std::thread::Builder::new().name("vkback-shaderdb".into()).spawn(move || {
            loop {
                let batch = w2.take();
                // A panic in one batch must not end the thread: every later write would be lost.
                crate::xlate::guarded("shader database write", || w2.write_batch(&batch, tr.as_deref(), source.as_deref(), &done));
            }
        });
        if let Err(e) = spawned {
            w.error(&format!("no thread for the shader database writer: {e}"));
        }
        w
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        umem::lockwait::lock(&self.q).unwrap_or_else(|e| e.into_inner())
    }

    fn error(&self, e: &str) {
        if self.first_error.set(e.to_owned()).is_ok() {
            eprintln!("vkback: ERROR shader database: {e} (counted; what was not written is translated or recorded again in a later run)");
        }
    }

    /// Hands `w` to the thread. Never waits for the disk: when more than the limit is waiting
    /// (the disk or another process's lock holds the thread up), `w` is dropped and counted, and
    /// `false` returned; the caller keeps what the run still needs of it in memory.
    pub fn push(&self, w: Write) -> bool {
        let n = w.bytes();
        let mut q = self.lock();
        if q.bytes + n > self.limit && !q.items.is_empty() {
            drop(q);
            if self.dropped.fetch_add(1, Relaxed) == 0 {
                eprintln!("vkback: shader database writer behind by more than {} MB: writes dropped (counted)", self.limit >> 20);
            }
            return false;
        }
        q.bytes += n;
        q.shared += w.shared_bytes();
        q.items.push_back(w);
        drop(q);
        self.pushed.fetch_add(1, Relaxed);
        self.wake.notify_one();
        true
    }

    /// The thread's next batch (waits for one).
    fn take(&self) -> Vec<Write> {
        let mut q = self.lock();
        q.writing = false;
        while q.items.is_empty() {
            self.idle.notify_all();
            q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        let (mut batch, mut bytes, mut shared) = (vec![], 0, 0);
        while let Some(w) = q.items.pop_front() {
            bytes += w.bytes();
            shared += w.shared_bytes();
            batch.push(w);
            if bytes >= BATCH_BYTES {
                break;
            }
        }
        q.bytes -= bytes;
        q.shared -= shared;
        q.writing = true;
        batch
    }

    fn write_batch(&self, batch: &[Write], tr: Option<&Path>, source: Option<&Path>, done: &dyn Fn(&Write)) {
        for (kind, path) in [(Kind::Source, source), (Kind::Translations, tr)] {
            let part: Vec<&Write> = batch.iter().filter(|w| w.kind() == kind).collect();
            if part.is_empty() {
                continue;
            }
            let r = match path {
                Some(p) => with(p, kind, |db| db.write(part.iter().copied())),
                None => Err(format!("no {kind:?} database in this run")),
            };
            match r {
                Ok(()) => {
                    self.written.fetch_add(part.len() as u64, Relaxed);
                    part.iter().for_each(|w| done(w));
                }
                // Not tried again: the lock's patience (`BUSY`) is over or the file is not
                // writable, and the queue behind this batch grows meanwhile.
                Err(e) => {
                    self.failed.fetch_add(part.len() as u64, Relaxed);
                    self.error(&e);
                }
            }
        }
    }

    /// Bytes waiting in the queue now (what [`push`](Writer::push) measures against the limit).
    pub fn queued_bytes(&self) -> usize {
        self.lock().bytes
    }

    /// Bytes waiting in the queue that only the queue holds: [`queued_bytes`](Writer::queued_bytes)
    /// less the container and SPIR-V payloads whose `Arc` `shader::Mem` keeps until the commit.
    /// The footprint's writer bucket (#275).
    ///
    /// INVARIANT (#275): the footprint's `named` sum counts a queued container or SPIR-V once (in
    /// its `Mem` bucket), not again here (`footprint_buckets_count_a_queued_container_once`).
    pub fn queued_own_bytes(&self) -> usize {
        let q = self.lock();
        q.bytes - q.shared
    }

    /// The bytes that may wait before [`push`](Writer::push) drops a write.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Waits until everything pushed is written or lost (tools and tests); `false` past `timeout`.
    pub fn flush(&self, timeout: Duration) -> bool {
        let q = self.lock();
        let (_q, t) = self.idle.wait_timeout_while(q, timeout, |q| !q.items.is_empty() || q.writing).unwrap_or_else(|e| e.into_inner());
        !t.timed_out()
    }

    /// For the periodic line.
    pub fn report(&self) -> String {
        let waiting = self.lock().bytes;
        let first = self.first_error.get().map(|e| format!(" (first: {e})")).unwrap_or_default();
        format!(
            "writes {} written, {} waiting ({:.1} MB), {} dropped (writer behind), {} lost to errors{first}",
            self.written.load(Relaxed),
            self.pushed.load(Relaxed) - self.written.load(Relaxed) - self.failed.load(Relaxed),
            waiting as f64 / (1 << 20) as f64,
            self.dropped.load(Relaxed),
            self.failed.load(Relaxed)
        )
    }
}

#[cfg(test)]
mod tests;
