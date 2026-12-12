//! Releasing the console shader containers a run keeps in memory once the shader store has them
//! (#275), and what the shader side of the host footprint holds (`crate::footprint`).
//!
//! **What is held.** `Mem::containers` maps `<stage>-<hash>` to `None` (the store's database has
//! the bytes: the renderer and the translation threads read them from there, `Tools::container`) or
//! `Some(bytes)` while the store does not: not committed yet, or a run without a store. The
//! writer's `done` callback (`Mem::written`) drops the bytes the moment the commit lands, so in a
//! healthy run the `Some` entries only live for the writer's queue time. Two cases keep them:
//! a write the writer dropped because its queue was over `WRITER_LIMIT` (`Writer::push` returns
//! `false`; "the bytes stay in memory") or lost to a database error, and a run without a store.
//!
//! **The release pass** (`Tools::release_after_warmup`, run on a translation thread once the
//! store's warm-up is over and again every `RELEASE_EVERY`): for every `Some` entry whose bytes only
//! the map holds (`Arc::strong_count == 1`: no translation job and no queued write holds them) the
//! bytes are handed to the writer again (`Write::Container` is `INSERT OR IGNORE`, so a repeat is
//! harmless), and `Mem::written` releases them at the commit as always. Entries somebody else holds
//! are left for a later pass (`in_use`). A run without a store never releases (`pinned`): the memory is
//! the only copy.
//!
//! INVARIANT (#275): bytes leave the map **only** through `Mem::written`, i.e. after a commit of
//! that very `Arc` (`ptr_eq`). A pass never sets a slot to `None` itself, so a container that was not
//! persisted can never be released and a late pipeline compile (`Tools::container`) always finds it
//! in memory or in the database. A holder's own `Arc` stays valid whatever the map does. Rule 7:
//! the release is non-blocking (it hands bytes to the writer and returns; nothing waits for the
//! commit) and the correctness path (the re-load from the store) is the existing
//! `Tools::container`, which the tests exercise after a release.
use super::*;

/// How often a pass runs after the first one (the writer may have dropped more since).
pub const RELEASE_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

/// `BOXON_SHADER_RELEASE`: on unless `0`, `off` or `false`. Pure: the caller reads the environment.
pub fn release_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Cumulative counters of the release passes, for the periodic line.
#[derive(Default)]
pub struct Counters {
    pub passes: AtomicU64,
    /// Containers handed to the writer again by a pass, and their bytes.
    pub resubmitted: AtomicU64,
    pub resubmitted_bytes: AtomicU64,
    /// Entries a pass skipped because a job or a queued write held the bytes.
    pub in_use: AtomicU64,
    /// Entries a pass could not release for lack of a store (counted per pass).
    pub pinned: AtomicU64,
    /// Handed-over bytes the writer refused (queue full): tried again at the next pass.
    pub refused: AtomicU64,
}

/// What the containers hold in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    /// Entries with bytes in memory, and their total.
    pub entries: usize,
    pub bytes: u64,
    /// Entries known to the store without bytes (`None`).
    pub released: usize,
}

/// One pass's result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pass {
    pub resubmitted: usize,
    pub resubmitted_bytes: u64,
    pub in_use: usize,
    pub pinned: usize,
    pub refused: usize,
}

impl Mem {
    /// The containers in memory now (a brief lock; no file is touched).
    pub fn held(&self) -> Held {
        let c = lk(&self.containers);
        let mut h = Held::default();
        for v in c.values() {
            match v {
                Some(b) => {
                    h.entries += 1;
                    h.bytes += b.len() as u64;
                }
                None => h.released += 1,
            }
        }
        h
    }

    /// SPIR-V translated in this run and not committed yet: (entries, bytes).
    pub fn code_unwritten(&self) -> (usize, u64) {
        let c = lk(&self.code);
        (c.len(), c.values().map(|b| b.len() as u64).sum())
    }

    /// Translations whose interface is in memory.
    pub fn interfaces_held(&self) -> usize {
        lk(&self.shaders).len()
    }

    /// One release pass. `has_store`: the run's store can hold the bytes (else nothing is released).
    /// `persist(stage, hash, bytes)` hands the bytes to the writer and says whether it took them.
    /// Releasing itself happens in [`Mem::written`] at the commit (see the module text).
    pub fn release_pass(
        &self,
        has_store: bool,
        mut persist: impl FnMut(&str, &str, &Arc<Vec<u8>>) -> bool,
    ) -> Pass {
        // INVARIANT (#275): this pass never sets a slot to `None`; `Mem::written` does, at a commit.
        let mut pass = Pass::default();
        let mut todo: Vec<(String, String, Arc<Vec<u8>>)> = vec![];
        {
            let c = lk(&self.containers);
            for (name, slot) in c.iter() {
                let Some(bytes) = slot else { continue };
                if !has_store {
                    pass.pinned += 1;
                } else if Arc::strong_count(bytes) > 1 {
                    pass.in_use += 1;
                } else if let Some((stage, hash)) = name.split_once('-') {
                    todo.push((stage.to_owned(), hash.to_owned(), bytes.clone()));
                }
            }
        }
        // No lock of the map is held across `persist`: `Mem::written` takes it on the writer's thread
        // (and, with no writer, on this one).
        for (stage, hash, bytes) in todo {
            if persist(&stage, &hash, &bytes) {
                pass.resubmitted += 1;
                pass.resubmitted_bytes += bytes.len() as u64;
            } else {
                pass.refused += 1;
            }
        }
        let k = &self.release;
        k.passes.fetch_add(1, Relaxed);
        k.resubmitted.fetch_add(pass.resubmitted as u64, Relaxed);
        k.resubmitted_bytes
            .fetch_add(pass.resubmitted_bytes, Relaxed);
        k.in_use.fetch_add(pass.in_use as u64, Relaxed);
        k.pinned.fetch_add(pass.pinned as u64, Relaxed);
        k.refused.fetch_add(pass.refused as u64, Relaxed);
        pass
    }
}

impl Tools {
    /// Whether the run has a store the containers can be read back from.
    pub fn has_store(&self) -> bool {
        matches!(self.containers, Containers::Store(Some(_)))
    }

    /// Runs a release pass: containers only the map holds go to the writer again and leave memory
    /// at the commit. Non-blocking: never waits for the writer. On a translation thread.
    pub fn release_after_warmup(&self) -> Pass {
        let Containers::Store(Some(_)) = &self.containers else {
            return self.mem.release_pass(false, |_, _, _| false);
        };
        self.mem.release_pass(true, |stage, hash, bytes| {
            let w = Write::Container {
                stage: stage.to_owned(),
                hash: hash.to_owned(),
                code: bytes.clone(),
            };
            match &self.writer {
                Some(writer) => writer.push(w),
                None => self
                    .write_now(std::slice::from_ref(&w))
                    .map(|()| self.mem.written(&w))
                    .is_ok(),
            }
        })
    }

    /// The shader side of the footprint buckets (`crate::footprint::Buckets`).
    pub fn footprint_buckets(&self) -> crate::footprint::Buckets {
        let h = self.mem.held();
        let (code_n, code_b) = self.mem.code_unwritten();
        let mut b = crate::footprint::Buckets {
            containers: h.bytes,
            containers_n: h.entries as u64,
            code_unwritten: code_b,
            code_unwritten_n: code_n as u64,
            interfaces_n: self.mem.interfaces_held() as u64,
            writer_queue: self.writer.as_ref().map_or(0, |w| w.queued_bytes() as u64),
            ..Default::default()
        };
        crate::footprint::static_gauges(&mut b);
        b
    }

    /// For the periodic line: what the passes did.
    pub fn release_report(&self) -> String {
        let k = &self.mem.release;
        let h = self.mem.held();
        format!(
            "container release: {} passes, {} handed to the writer again ({:.1} MB), {} skipped in use, {} pinned (no store), {} refused; held now {} ({:.1} MB), {} in the store only",
            k.passes.load(Relaxed),
            k.resubmitted.load(Relaxed),
            k.resubmitted_bytes.load(Relaxed) as f64 / (1 << 20) as f64,
            k.in_use.load(Relaxed),
            k.pinned.load(Relaxed),
            k.refused.load(Relaxed),
            h.entries,
            h.bytes as f64 / (1 << 20) as f64,
            h.released
        )
    }
}
