use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
    fallback_root: Option<PathBuf>,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        boxon_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        let fallback_root = infer_legacy_cache_root(&root);
        Ok(Cache {
            root,
            fallback_root,
        })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        path_under(&self.root, key)
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        if path.is_file() {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache hit");
            return Ok(path);
        }
        if let Some(fallback) = self
            .fallback_root
            .as_ref()
            .map(|r| path_under(r, &key))
            .filter(|p| p.is_file())
        {
            tracing::trace!(
                converter = converter.id(),
                key = %key.to_hex(),
                "cache hit (legacy fallback)"
            );
            return Ok(fallback);
        }
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let dir = path.parent().expect("hashed path has a parent");
        std::fs::create_dir_all(dir)?;
        // Write-then-rename so readers never see partial output.
        let tmp = tempfile_in(dir);
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                // Reusing an abandoned staging file (e.g. reused PID after a crash)
                // is safe once truncated.
                std::fs::OpenOptions::new()
                    .write(true)
                    .truncate(true)
                    .open(&tmp)?
            }
            Err(err) => return Err(err.into()),
        };
        let written = file.write_all(&output);
        drop(file);
        let published = written.and_then(|()| std::fs::rename(&tmp, &path));
        if published.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        published?;
        Ok(path)
    }
}

fn path_under(root: &Path, key: &CacheKey) -> PathBuf {
    let hex = key.to_hex();
    root.join(&hex[..2]).join(&hex[2..])
}

fn infer_legacy_cache_root(root: &Path) -> Option<PathBuf> {
    const LEGACY: &str = "victory";
    let raw = root.to_str()?.trim_end_matches(['/', '\\']);
    for suffix in ["/Boxon/cache", "/boxon/cache"] {
        if raw.len() >= suffix.len() {
            let split = raw.len() - suffix.len();
            let tail = &raw[split..];
            if tail.replace('\\', "/") == suffix {
                let prefix = &raw[..split];
                let sep1 = if tail.starts_with('\\') { '\\' } else { '/' };
                let sep2 = if tail[1..].contains('\\') { '\\' } else { '/' };
                let candidate = PathBuf::from(format!("{prefix}{sep1}{LEGACY}{sep2}cache"));
                return candidate.is_dir().then_some(candidate);
            }
        }
    }
    None
}

fn tempfile_in(dir: &Path) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    struct Upper {
        version: u32,
        runs: AtomicUsize,
    }

    impl Converter for Upper {
        fn id(&self) -> &'static str {
            "test.upper"
        }
        fn version(&self) -> u32 {
            self.version
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            self.runs.fetch_add(1, Ordering::Relaxed);
            Ok(input.to_ascii_uppercase())
        }
    }

    #[test]
    fn converts_once_then_hits() {
        let _guard = one_at_a_time();
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let a = cache.get_or_convert(&conv, b"abc").unwrap();
        let b = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(a, b);
        assert_eq!(std::fs::read(&a).unwrap(), b"ABC");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn failed_publication_removes_the_staging_file() {
        let _guard = one_at_a_time();
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let path = cache.path_for(&CacheKey::new(&conv, b"abc"));
        std::fs::create_dir_all(&path).unwrap();

        assert!(cache.get_or_convert(&conv, b"abc").is_err());
        assert!(path.is_dir());
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn a_stale_staging_file_does_not_fail_a_conversion() {
        let _guard = one_at_a_time();
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let path = cache.path_for(&CacheKey::new(&conv, b"abc"));
        let dir = path.parent().unwrap();
        std::fs::create_dir_all(dir).unwrap();
        let next = TEMP_COUNTER.load(Ordering::Relaxed);
        let stale = dir.join(format!(".tmp-{}-{next}", std::process::id()));
        std::fs::write(&stale, b"stale leftover bytes").unwrap();

        let published = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(published, path);
        assert_eq!(std::fs::read(&published).unwrap(), b"ABC");
        assert!(!stale.exists());
    }

    #[test]
    fn version_bump_invalidates() {
        let _guard = one_at_a_time();
        let v1 = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let v2 = Upper {
            version: 2,
            runs: AtomicUsize::new(0),
        };
        assert_ne!(CacheKey::new(&v1, b"x"), CacheKey::new(&v2, b"x"));
    }

    #[test]
    fn refuses_cache_inside_repo() {
        let _guard = one_at_a_time();
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        assert!(Cache::open(inside).is_err());
    }

    #[test]
    fn read_only_legacy_fallback_hits_while_new_writes_target_boxon_cache() {
        let _guard = one_at_a_time();
        let tmp = tempfile::tempdir().unwrap();
        let legacy_root = tmp.path().join("victory").join("cache");
        let legacy_cache = Cache::open(&legacy_root).unwrap();
        let seed_conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let seeded_path = legacy_cache.get_or_convert(&seed_conv, b"abc").unwrap();
        assert_eq!(seed_conv.runs.load(Ordering::Relaxed), 1);

        for boxon_name in ["boxon", "Boxon"] {
            let boxon_root = tmp.path().join(boxon_name).join("cache");
            let boxon_cache = Cache::open(&boxon_root).unwrap();
            let hit_conv = Upper {
                version: 1,
                runs: AtomicUsize::new(0),
            };
            let hit_key = CacheKey::new(&hit_conv, b"abc");
            let hit_path = boxon_cache.get_or_convert(&hit_conv, b"abc").unwrap();
            assert_eq!(hit_path, seeded_path);
            assert_eq!(hit_conv.runs.load(Ordering::Relaxed), 0);
            assert!(!boxon_cache.path_for(&hit_key).exists());

            let fresh_input = format!("fresh-{boxon_name}");
            let new_path = boxon_cache
                .get_or_convert(&hit_conv, fresh_input.as_bytes())
                .unwrap();
            assert_eq!(hit_conv.runs.load(Ordering::Relaxed), 1);
            assert!(new_path.starts_with(&boxon_root));
            assert!(new_path.is_file());
            assert!(!legacy_cache.path_for(&CacheKey::new(&hit_conv, fresh_input.as_bytes())).exists());
        }
    }
}
