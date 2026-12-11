//! Retention of the translations databases (`db/tr-<key>.sqlite`).
//!
//! Every translator build or switch change makes a new key and so a new database of several GB;
//! nothing reads the old ones again unless that very build runs again. `vk-store prune` and the end
//! of `vk-store warm` keep the [`KEEP`] most recently used keys.
//!
//! A database is its `.sqlite` file and its `-wal` / `-shm` sidecars: one group, ranked by the
//! newest modification time of the three, removed together. Only `tr-*` names are ever candidates,
//! so `source.sqlite` (what only a game run can give) is out of reach.
//!
//! Dataflow: a directory listing in, file removals out. No connection is opened. Runs on
//! `vk-store`'s main thread, never in the game or renderer.

use std::collections::BTreeMap;
use std::io::ErrorKind::NotFound;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// How many translator keys are kept when the caller names no number.
pub const KEEP: usize = 4;

struct Group {
    stem: String,
    files: Vec<(PathBuf, u64)>,
    newest: SystemTime,
}

/// `tr-<key>` of a database file or sidecar name; `None` for every other file.
fn stem_of(name: &str) -> Option<&str> {
    let main = name.strip_suffix("-wal").or_else(|| name.strip_suffix("-shm")).unwrap_or(name);
    main.strip_suffix(".sqlite").filter(|s| s.starts_with("tr-"))
}

/// The databases under `base`, most recently modified first. A missing `base` holds none.
fn groups(base: &Path) -> Result<Vec<Group>, String> {
    let said = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let listing = match std::fs::read_dir(base) {
        Ok(l) => l,
        Err(e) if e.kind() == NotFound => return Ok(Vec::new()),
        Err(e) => return Err(said(base, e)),
    };
    let mut by_stem: BTreeMap<String, Group> = BTreeMap::new();
    for ent in listing {
        let ent = ent.map_err(|e| said(base, e))?;
        let name = ent.file_name();
        let Some(stem) = name.to_str().and_then(stem_of) else { continue };
        let path = ent.path();
        // A sidecar can go away between the listing and here (SQLite removes it on close).
        let meta = match ent.metadata() {
            Ok(m) => m,
            Err(e) if e.kind() == NotFound => continue,
            Err(e) => return Err(said(&path, e)),
        };
        if !meta.is_file() {
            continue;
        }
        let modified = meta.modified().map_err(|e| said(&path, e))?;
        let group = by_stem.entry(stem.to_owned()).or_insert_with(|| Group { stem: stem.to_owned(), files: Vec::new(), newest: modified });
        group.newest = group.newest.max(modified);
        group.files.push((path, meta.len()));
    }
    let mut out: Vec<Group> = by_stem.into_values().collect();
    out.sort_by(|a, b| b.newest.cmp(&a.newest).then_with(|| a.stem.cmp(&b.stem)));
    Ok(out)
}

/// Removes every database under `base` except the `keep` most recently modified ones and
/// `protect` (a key, `tr-<hex>`), which stays however old it is. With `dry_run` nothing is
/// removed. Each file is told to `log`. Returns the number of databases and bytes removed (or,
/// dry, that would be).
///
/// `base` is the translations folder (`<store>/db`). A game that still has a removed database open
/// keeps its handle on Unix; its next start translates again.
pub fn prune(base: &Path, keep: usize, protect: Option<&str>, dry_run: bool, log: &mut dyn FnMut(String)) -> Result<(usize, u64), String> {
    let (mut databases, mut bytes) = (0, 0u64);
    for mut group in groups(base)?.into_iter().skip(keep) {
        if protect == Some(group.stem.as_str()) {
            continue;
        }
        // INVARIANT (store-retention): sidecars go first and the `.sqlite` last (reverse name
        // order), and a failure stops there: a `-wal` left beside no database would be replayed
        // into the next file made under that name.
        group.files.sort_by(|a, b| b.0.cmp(&a.0));
        for (path, len) in &group.files {
            if !dry_run {
                match std::fs::remove_file(path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == NotFound => continue,
                    Err(e) => return Err(format!("remove {}: {e}", path.display())),
                }
            }
            bytes += len;
            let verb = if dry_run { "would remove" } else { "removed" };
            log(format!("{verb} {} ({:.1} MB)", path.display(), *len as f64 / 1048576.0));
        }
        databases += 1;
    }
    Ok((databases, bytes))
}

/// Marks `db` as used now, for [`prune`]'s ranking: a warm that finds everything cached writes
/// nothing. A missing file is left missing.
pub fn touch(db: &Path) -> std::io::Result<()> {
    // INVARIANT (store-retention): by path, never through a descriptor of our own: closing any
    // descriptor of a file drops this process's POSIX locks on it, SQLite's among them.
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(db.as_os_str().as_bytes())?;
        // SAFETY: `path` is a NUL-terminated string that outlives the call; null times mean now.
        if unsafe { libc::utimensat(libc::AT_FDCWD, path.as_ptr(), std::ptr::null(), 0) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::File::options().write(true).open(db)?.set_modified(SystemTime::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::time::Duration;

    /// A file of `len` bytes last modified `age` seconds ago.
    fn put(dir: &Path, name: &str, len: usize, age: u64) {
        let path = dir.join(name);
        std::fs::write(&path, vec![0u8; len]).unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(SystemTime::now() - Duration::from_secs(age)).unwrap();
    }

    /// A database and both sidecars, 16 bytes each.
    fn put_db(dir: &Path, stem: &str, age: u64) {
        for suffix in ["", "-wal", "-shm"] {
            put(dir, &format!("{stem}.sqlite{suffix}"), 16, age);
        }
    }

    fn names(dir: &Path) -> BTreeSet<String> {
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect()
    }

    fn db_names(stems: &[&str]) -> BTreeSet<String> {
        stems.iter().flat_map(|s| ["", "-wal", "-shm"].map(|x| format!("{s}.sqlite{x}"))).collect()
    }

    #[test]
    fn keeps_the_newest_and_never_touches_other_files() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        for (stem, age) in [("tr-a", 100), ("tr-b", 200), ("tr-c", 300), ("tr-d", 400)] {
            put_db(dir, stem, age);
        }
        // Older than every translations database, and still not a candidate.
        let others = ["source.sqlite", "source.sqlite-wal", "source.sqlite-shm", "tr-notes.txt", "other.sqlite"];
        for name in others {
            put(dir, name, 16, 10_000);
        }
        std::fs::create_dir(dir.join("tr-folder.sqlite")).unwrap();

        let mut said = Vec::new();
        let got = prune(dir, 2, None, false, &mut |l| said.push(l)).unwrap();
        assert_eq!(got, (2, 6 * 16));
        assert_eq!(said.len(), 6);
        let mut left = db_names(&["tr-a", "tr-b"]);
        left.extend(others.map(String::from));
        left.insert("tr-folder.sqlite".to_owned());
        assert_eq!(names(dir), left);
    }

    #[test]
    fn a_group_is_as_new_as_its_newest_file() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        // tr-a's database file is the oldest of all, its WAL the newest.
        put(dir, "tr-a.sqlite", 16, 900);
        put(dir, "tr-a.sqlite-wal", 16, 10);
        put(dir, "tr-a.sqlite-shm", 16, 900);
        put_db(dir, "tr-b", 100);

        assert_eq!(prune(dir, 1, None, false, &mut |_| {}).unwrap(), (1, 3 * 16));
        assert_eq!(names(dir), db_names(&["tr-a"]));
    }

    #[test]
    fn dry_run_reports_and_removes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        put_db(dir, "tr-a", 100);
        put_db(dir, "tr-b", 200);
        let before = names(dir);

        let mut said = Vec::new();
        assert_eq!(prune(dir, 1, None, true, &mut |l| said.push(l)).unwrap(), (1, 3 * 16));
        assert!(said.iter().all(|l| l.starts_with("would remove ") && l.contains("tr-b.sqlite")), "{said:?}");
        assert_eq!(names(dir), before);
    }

    #[test]
    fn the_protected_key_stays_beside_the_newest() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        put_db(dir, "tr-a", 100);
        put_db(dir, "tr-b", 200);
        put_db(dir, "tr-c", 300);

        assert_eq!(prune(dir, 1, Some("tr-c"), false, &mut |_| {}).unwrap(), (1, 3 * 16));
        assert_eq!(names(dir), db_names(&["tr-a", "tr-c"]));
        assert_eq!(prune(dir, 0, Some("tr-c"), false, &mut |_| {}).unwrap(), (1, 3 * 16));
        assert_eq!(names(dir), db_names(&["tr-c"]));
    }

    #[test]
    fn nothing_to_do_without_a_folder_or_with_few_databases() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(prune(&tmp.path().join("absent"), KEEP, None, false, &mut |_| {}).unwrap(), (0, 0));
        put_db(tmp.path(), "tr-a", 100);
        assert_eq!(prune(tmp.path(), KEEP, None, false, &mut |_| {}).unwrap(), (0, 0));
        assert_eq!(names(tmp.path()), db_names(&["tr-a"]));
    }

    #[test]
    fn a_touched_database_ranks_newest() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        put_db(dir, "tr-a", 100);
        put_db(dir, "tr-b", 900);
        touch(&dir.join("tr-b.sqlite")).unwrap();
        assert!(touch(&dir.join("tr-absent.sqlite")).is_err());

        prune(dir, 1, None, false, &mut |_| {}).unwrap();
        assert_eq!(names(dir), db_names(&["tr-b"]));
    }
}
