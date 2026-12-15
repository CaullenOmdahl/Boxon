//! Diagnostics-only census of unmapped D3D12.X ABI hints, sync flags, enhanced barrier group
//! shapes, `SetName` frequency, and unimplemented vtable slot calls (`#484`).
//!
//! Ownership & Threading: Lock-free `AtomicU64` call counters paired with bounded `Mutex<Vec<(K, u64)>>`
//! distinct-value tables (following the `#214` `vrs_census` and `#215` `slot_470` pattern).
//!
//! // INVARIANT (#484): This module is compiled ONLY under `#[cfg(feature = "diagnostics")]`.
//! // Release builds carry zero census counters, locks, or pointer reads. Every title pointer
//! // read (`Signal2X`, `BarrierGroups`) uses fault-safe `crate::safecopy::read_into` and never
//! // directly dereferences untrusted memory.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bounded distinct-value frequency table with power-of-two summary logging.
pub(crate) struct CensusTable<K: Copy + Eq + 'static, const CAP: usize> {
    calls: AtomicU64,
    overflow: AtomicU64,
    seen: Mutex<Vec<(K, u64)>>,
}

impl<K: Copy + Eq + 'static, const CAP: usize> CensusTable<K, CAP> {
    pub(crate) const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            overflow: AtomicU64::new(0),
            seen: Mutex::new(Vec::new()),
        }
    }

    /// Records one occurrence of `key`, logging on each new distinct value (up to `CAP`) and
    /// emitting a totals summary at every power-of-two call count `>= 1024`.
    pub(crate) fn record<F>(&self, label: &'static str, key: K, fmt_key: F) -> u64
    where
        F: Fn(K) -> String,
    {
        let calls = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, n)) = seen.iter_mut().find(|(k, _)| *k == key) {
            *n += 1;
        } else if seen.len() < CAP {
            seen.push((key, 1));
            tracing::warn!(
                key = %fmt_key(key),
                calls,
                distinct = seen.len(),
                "{label}: a new value"
            );
        } else {
            self.overflow.fetch_add(1, Ordering::Relaxed);
        }
        if calls.is_power_of_two() && calls >= 1024 {
            let counts: Vec<String> = seen.iter().map(|(k, n)| format!("{}:{n}", fmt_key(*k))).collect();
            let overflow = self.overflow.load(Ordering::Relaxed);
            tracing::warn!(
                calls,
                overflow,
                values = %counts.join(" "),
                "{label}: totals"
            );
        }
        calls
    }
}

static DRIVER_HINT: CensusTable<(u64, u64), 32> = CensusTable::new();
static EXECUTE_X: CensusTable<(u32, bool), 32> = CensusTable::new();
static SIGNAL2_X: CensusTable<(u8, u64, u64), 32> = CensusTable::new();
static DEPTH_ORDER: CensusTable<u64, 32> = CensusTable::new();
static ROOT_SIG: CensusTable<bool, 4> = CensusTable::new();
static BARRIER_GROUPS: CensusTable<(u32, u32, u8), 32> = CensusTable::new();
static SET_NAME: CensusTable<bool, 4> = CensusTable::new();
static MISSING_SLOTS: CensusTable<(usize, usize), 64> = CensusTable::new();

/// Records a `DriverHintX(feature, value)` call (`list.rs` slot 99 / newer 101).
pub(crate) fn driver_hint(feature: u64, value: u64) {
    DRIVER_HINT.record("abi census DriverHintX", (feature, value), |(f, v)| {
        format!("{f:#x}={v:#x}")
    });
}

/// Records an `ExecuteCommandLists2X(token, flags)` call (`queue.rs` slot 33 / newer 35).
pub(crate) fn execute_x(token: u64, flags: u32) {
    EXECUTE_X.record("abi census ExecuteCommandLists2X", (flags, token != 0), |(fl, nz)| {
        format!("flags={fl:#x}/tok_nz={nz}")
    });
}

/// Fault-safe copy from title memory on Windows (`crate::safecopy::read_into`), and direct copy
/// for non-Windows unit-test buffers.
fn safe_read(src: *const u8, dst: &mut [u8]) -> bool {
    if src.is_null() {
        return false;
    }
    #[cfg(windows)]
    {
        crate::safecopy::read_into(src, dst)
    }
    #[cfg(not(windows))]
    {
        // SAFETY: only called on non-Windows hosts by unit tests passing valid local slices.
        unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
        true
    }
}

/// Computes a lightweight FNV-1a fingerprint over up to 32 bytes read fault-safely from a title
/// pointer (`0` for null, `u64::MAX` for unreadable).
fn hash_title_ptr(ptr: *const u8) -> (u8, u64) {
    if ptr.is_null() {
        return (0, 0);
    }
    let mut buf = [0u8; 32];
    if !safe_read(ptr, &mut buf) {
        return (2, u64::MAX);
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in buf {
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    (1, h)
}

/// Records a `Signal2X(bottom, top)` call (`queue.rs` slot 32 / newer 34) using fault-safe reads.
pub(crate) fn signal2_x(bottom: *const u8, top: *const u8) {
    let (bs, bh) = hash_title_ptr(bottom);
    let (ts, th) = hash_title_ptr(top);
    let state = (bs & 0x3) | ((ts & 0x3) << 2);
    SIGNAL2_X.record("abi census Signal2X", (state, bh, th), |(st, b, t)| {
        format!("st={st:#x}/b={b:#x}/t={t:#x}")
    });
}

/// Records a pixel-shader depth-order hint call (`list.rs` slot 73 `0x248` / newer 75 `0x258`).
pub(crate) fn pixel_depth_order(value: u64) {
    DEPTH_ORDER.record("abi census list slot 0x248/0x258 (PSDepthOrder)", value, |v| {
        format!("{v:#x}")
    });
}

/// Records a compute/graphics root-signature bind (`list.rs` slots 33/34 `0x108`/`0x110`).
pub(crate) fn root_signature(non_null: bool) {
    ROOT_SIG.record("abi census list slot 0x108/0x110 (SetRootSignature)", non_null, |nz| {
        if nz { "non_null".into() } else { "null".into() }
    });
}

/// Records enhanced `BarrierGroups(count, groups)` shapes (`list.rs` newer slot 146 `0x490`).
/// Flag bits: `1` = null `groups` pointer, `2` = unreadable header, `4` = unknown group kind (`>= 3`).
pub(crate) fn barrier_groups(count: u32, groups: *const u8) {
    if groups.is_null() {
        BARRIER_GROUPS.record("abi census BarrierGroups", (u32::MAX, count, 1), |(k, n, f)| {
            format!("kind={k:#x}/n={n}/f={f}")
        });
        return;
    }
    if count == 0 {
        BARRIER_GROUPS.record("abi census BarrierGroups", (u32::MAX, 0, 0), |(k, n, f)| {
            format!("kind={k:#x}/n={n}/f={f}")
        });
        return;
    }
    const GROUP: usize = 16;
    let limit = (count as usize).min(64);
    for i in 0..limit {
        let mut hdr = [0u8; GROUP];
        // SAFETY: `groups.add(i * GROUP)` is only passed to fault-safe `safe_read`.
        let ptr = unsafe { groups.add(i * GROUP) };
        if !safe_read(ptr, &mut hdr) {
            BARRIER_GROUPS.record("abi census BarrierGroups", (u32::MAX, i as u32, 2), |(k, n, f)| {
                format!("kind={k:#x}/n={n}/f={f}")
            });
            break;
        }
        let kind = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let n_barriers = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        let flag = if kind >= 3 { 4 } else { 0 };
        BARRIER_GROUPS.record("abi census BarrierGroups", (kind, n_barriers, flag), |(k, n, f)| {
            format!("kind={k}/n={n}/f={f}")
        });
    }
}

/// Records an `ID3D12Object::SetName` call (`non_empty = true` when a label was supplied).
pub(crate) fn set_name(non_empty: bool) {
    SET_NAME.record("abi census ID3D12Object::SetName", non_empty, |ne| {
        if ne { "named".into() } else { "empty".into() }
    });
}

/// Records a call to an unimplemented vtable slot (`object::missing`).
pub(crate) fn missing_slot(kind: usize, slot: usize, kind_name: &'static str) {
    MISSING_SLOTS.record("abi census missing vtable slot", (kind, slot), |(_, s)| {
        format!("{kind_name}@{:#x}", s * 8)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_table_dedups_and_bounds_distinct_entries_484() {
        let t: CensusTable<u64, 4> = CensusTable::new();
        for i in 0..10u64 {
            t.record("test", i, |v| format!("{v}"));
        }
        t.record("test", 0, |v| format!("{v}"));
        t.record("test", 1, |v| format!("{v}"));
        let seen = t.seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        assert_eq!(seen[0], (0, 2));
        assert_eq!(seen[1], (1, 2));
        assert_eq!(t.calls.load(Ordering::Relaxed), 12);
        assert_eq!(t.overflow.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn signal2_x_handles_null_and_valid_buffers_without_fault_484() {
        let a = [0x11u8; 32];
        let b = [0x22u8; 32];
        assert_eq!(hash_title_ptr(std::ptr::null()), (0, 0));
        let (st_a, h_a) = hash_title_ptr(a.as_ptr());
        let (st_b, h_b) = hash_title_ptr(b.as_ptr());
        assert_eq!(st_a, 1);
        assert_eq!(st_b, 1);
        assert_ne!(h_a, h_b);
        signal2_x(std::ptr::null(), std::ptr::null());
        signal2_x(a.as_ptr(), b.as_ptr());
    }

    #[test]
    fn barrier_groups_handles_null_zero_and_unknown_kind_484() {
        barrier_groups(1, std::ptr::null());
        let mut raw = [0u8; 16];
        raw[0..4].copy_from_slice(&99u32.to_le_bytes());
        raw[4..8].copy_from_slice(&2u32.to_le_bytes());
        barrier_groups(0, raw.as_ptr());
        barrier_groups(1, raw.as_ptr());
    }
}
