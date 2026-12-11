//! Worker-thread CCD / L3-cache placement for the PE side (`BOXON_CCD`, `BOXON_CCD_GROUPS`, #268).
//!
//! On a multi-CCD processor (a Ryzen 9 5900X has two) the title's threads and Boxon's own worker
//! threads share cores and L3 slices at random. The decision (`auto`, a domain index, a `0x` mask,
//! `off`; which of the `offload` / `renderer` groups) is made by the `ccd` crate, the same one the
//! native Unix library (`libvkback_unix.so`) uses with `sched_setaffinity`, so both halves of one
//! process agree. This module feeds it the topology the Windows API reports (under Wine: the host's
//! L3 domains) and applies the answer with `SetThreadAffinityMask`.
//!
//! Callers: `dstorage` workers and the XMA decoder (`boxon-hle`, group [`Group::Offload`]). The title's
//! own threads are never touched here (Phase B of #268 is not implemented).
//!
//! Threading: the plan is computed once (first caller, any thread) and is immutable; [`pin_worker_ccd`]
//! changes only the calling thread. The plan is logged once, at that first use.
//!
//! INVARIANT (#268): with `BOXON_CCD` unset or `off`, [`pin_worker_ccd`] touches nothing and
//! [`parallelism`] is `None` (the caller keeps `available_parallelism()`). A group that is not
//! selected is set to the process's full mask when the plan is active: no thread keeps a narrower mask
//! only because its creator had one.

use std::sync::OnceLock;

pub use ccd::Group;

/// The affinity mask (group 0) a thread of `group` must be set to under `plan`, or `None` when nothing is placed.
fn thread_mask(plan: &ccd::Plan, group: Group) -> Option<usize> {
    let cpus = plan.cpus_for(group)?;
    let mask = cpus
        .iter()
        .filter(|&&c| c < usize::BITS as usize)
        .fold(0usize, |m, &c| m | 1 << c);
    (mask != 0).then_some(mask)
}

/// The plan for this process, made on first use from `BOXON_CCD` / `BOXON_CCD_GROUPS` and the host topology.
fn plan() -> &'static ccd::Plan {
    static PLAN: OnceLock<ccd::Plan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let config = ccd::Config::from_lookup(crate::env::var);
        let (domains, allowed) = topology();
        let plan = ccd::plan(&config, &domains, &allowed);
        tracing::info!("{}", plan.describe());
        plan
    })
}

/// The L3 domains (as CPU lists) and the CPUs this process may run on.
#[cfg(windows)]
fn topology() -> (Vec<Vec<usize>>, Vec<usize>) {
    let domains = ccd::domains_from_lists(l3_masks().into_iter().map(|m| ccd::mask_cpus(m as u64)));
    (domains, process_cpus())
}

#[cfg(not(windows))]
fn topology() -> (Vec<Vec<usize>>, Vec<usize>) {
    (
        ccd::read_l3_domains(std::path::Path::new("/sys/devices/system/cpu")),
        ccd::allowed_cpus(),
    )
}

/// The processor mask of each level-3 cache (one per L3 domain), as `GetLogicalProcessorInformationEx` reports it.
#[cfg(windows)]
fn l3_masks() -> Vec<usize> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    let mut bytes = 0u32;
    // SAFETY: null buffer query retrieves required byte length in `bytes`.
    unsafe {
        GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes);
    }
    let mut l3_masks: Vec<usize> = Vec::new();
    if bytes == 0 {
        return l3_masks;
    }
    let mut buf = vec![0u8; bytes as usize];
    // SAFETY: `buf` is sized to `bytes` bytes as requested above.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(
            RelationCache,
            buf.as_mut_ptr()
                .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(),
            &mut bytes,
        )
    };
    if ok == 0 {
        return l3_masks;
    }
    let mut off = 0usize;
    while off + std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= bytes as usize {
        // SAFETY: `off` aligns to valid structs within `[0..bytes)` as written by Windows.
        let info = unsafe {
            &*buf
                .as_ptr()
                .add(off)
                .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()
        };
        if info.Relationship == RelationCache && info.Size as usize >= 32 {
            // SAFETY: union variant is `Cache` when `Relationship == RelationCache`
            // and `GroupMask` is populated for `RelationCache` entries.
            let mask = unsafe { info.Anonymous.Cache.Anonymous.GroupMask.Mask };
            // SAFETY: union variant is `Cache` when `Relationship == RelationCache`.
            if unsafe { info.Anonymous.Cache.Level } == 3 && mask != 0 && !l3_masks.contains(&mask)
            {
                l3_masks.push(mask);
            }
        }
        if info.Size == 0 {
            break;
        }
        off += info.Size as usize;
    }
    l3_masks
}

/// The logical processors (group 0) the process may run on.
#[cfg(windows)]
fn process_cpus() -> Vec<usize> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut process, mut system) = (0usize, 0usize);
    // SAFETY: `GetCurrentProcess()` is a valid pseudo-handle and both out parameters are valid `usize`s.
    let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) };
    if ok == 0 {
        Vec::new()
    } else {
        ccd::mask_cpus(process as u64)
    }
}

/// Places the calling worker thread for `group` when `BOXON_CCD` asks for it (`auto`, a domain index, a
/// `0x` mask; `off` or unset: nothing). A failure is logged and the thread keeps its mask.
pub fn pin_worker_ccd(group: Group) {
    let Some(mask) = thread_mask(plan(), group) else {
        return;
    };
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle for this worker thread.
        if unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) } == 0 {
            tracing::warn!(error = %std::io::Error::last_os_error(), mask = format_args!("{mask:#x}"), "BOXON_CCD: the worker could not be placed");
        }
    }
    #[cfg(not(windows))]
    if let Err(e) = ccd::apply(plan().cpus_for(group).unwrap_or_default()) {
        tracing::warn!(error = %e, mask = format_args!("{mask:#x}"), "BOXON_CCD: the worker could not be placed");
    }
}

/// The CPU count a pool of `group` should size itself from when `BOXON_CCD` is active (the domain's, so a
/// pool is not sized for CPUs it cannot use), or `None` when nothing is placed: keep `available_parallelism()`.
pub fn parallelism(group: Group) -> Option<usize> {
    plan().parallelism(group)
}

#[cfg(test)]
mod tests {
    use super::{Group, thread_mask};

    fn plan_for(spec: Option<&str>, groups: Option<&str>, domains: &[Vec<usize>]) -> ccd::Plan {
        let config = ccd::Config::from_lookup(|k| match k {
            "BOXON_CCD" => spec.map(str::to_owned),
            "BOXON_CCD_GROUPS" => groups.map(str::to_owned),
            _ => None,
        });
        ccd::plan(&config, domains, &(0..24).collect::<Vec<_>>())
    }

    fn two_ccd() -> Vec<Vec<usize>> {
        ccd::domains_from_lists([
            ccd::parse_cpu_list("0-5,12-17").unwrap(),
            ccd::parse_cpu_list("6-11,18-23").unwrap(),
        ])
    }

    #[test]
    fn auto_places_both_groups_on_the_last_domain() {
        let p = plan_for(Some("auto"), None, &two_ccd());
        assert_eq!(thread_mask(&p, Group::Offload), Some(0x00FC_0FC0));
        assert_eq!(thread_mask(&p, Group::Renderer), Some(0x00FC_0FC0));
        assert_eq!(p.parallelism(Group::Offload), Some(12));
    }

    #[test]
    fn index_and_mask_forms_keep_their_meaning() {
        assert_eq!(
            thread_mask(&plan_for(Some("0"), None, &two_ccd()), Group::Offload),
            Some(0x0003_F03F)
        );
        assert_eq!(
            thread_mask(&plan_for(Some("1"), None, &two_ccd()), Group::Offload),
            Some(0x00FC_0FC0)
        );
        assert_eq!(
            thread_mask(
                &plan_for(Some("0x00FC0FC0"), None, &two_ccd()),
                Group::Offload
            ),
            Some(0x00FC_0FC0)
        );
    }

    #[test]
    fn the_group_not_selected_gets_the_full_mask() {
        let p = plan_for(Some("auto"), Some("offload"), &two_ccd());
        assert_eq!(thread_mask(&p, Group::Offload), Some(0x00FC_0FC0));
        assert_eq!(thread_mask(&p, Group::Renderer), Some(0x00FF_FFFF));
    }

    #[test]
    fn off_unset_single_domain_and_bad_values_place_nothing() {
        let one = ccd::domains_from_lists([(0..24).collect::<Vec<_>>()]);
        for (spec, domains) in [
            (None, two_ccd()),
            (Some("off"), two_ccd()),
            (Some("auto"), one.clone()),
            (Some("1"), one),
            (Some("nope"), two_ccd()),
        ] {
            let p = plan_for(spec, None, &domains);
            assert_eq!(thread_mask(&p, Group::Offload), None, "{spec:?}");
            assert_eq!(thread_mask(&p, Group::Renderer), None, "{spec:?}");
            assert_eq!(p.parallelism(Group::Offload), None, "{spec:?}");
        }
    }
}
