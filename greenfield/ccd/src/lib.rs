//! CCD / L3-domain aware thread placement for Boxon's worker threads (`BOXON_CCD`, #268).
//!
//! On a multi-CCD processor (a Ryzen 9 5900X has two: L3 domains `0-5,12-17` and `6-11,18-23`)
//! nothing places Boxon's own worker threads, so they and the title's threads may share cores
//! (and L3 slices) at random. This crate decides *where* the workers go and applies it on Linux;
//! the Windows side (`boxon-core` `affinity.rs`, running the PE half under Wine) reuses the same
//! decision with the topology the Windows API reports and applies it with `SetThreadAffinityMask`.
//!
//! # Contract (`BOXON_CCD`)
//!
//! | value | meaning |
//! | :--- | :--- |
//! | unset, empty | no placement: every thread keeps what it inherited (today's behaviour) |
//! | `off` | the same, explicit (the kill switch) |
//! | `auto` | the last L3 domain ("CCD1" on two CCDs) |
//! | `<n>` | the n-th L3 domain, ordered by lowest CPU id (`n` wraps modulo the domain count) |
//! | `0x<hex>` | an explicit processor mask: bit `i` is logical CPU `i` (first 64 CPUs) |
//!
//! `auto` and `<n>` do nothing on a host with fewer than two L3 domains; a mask is explicit, so it is
//! honoured on any host. Every no-op says why in [`Plan::describe`], which each side logs once.
//! A bad value is never guessed at: the plan is inactive and says so.
//!
//! `BOXON_CCD_GROUPS` (`all`, the default, `offload` or `renderer`) picks which groups of threads
//! are placed, so the two can be A/B'd one at a time (see [`Group`]).
//!
//! # Threading and dataflow
//!
//! The plan is computed once per side (`host()` here) from the environment, `sysfs` and the
//! process's allowed CPUs, and is immutable afterwards. Each worker calls [`pin`] first thing in
//! its own thread body. When the plan is active a worker of a group that is *not* selected sets
//! the baseline (the process's allowed CPUs) explicitly, because Linux threads inherit their
//! creator's mask and `vkback-live` is created lazily from a title-side call: "no restriction"
//! must be set, not assumed. Pool sizes that follow `available_parallelism()` (which follows the
//! calling thread's mask on Linux) call [`parallelism`] instead, so they come from the target
//! domain, not from whichever mask the creating thread happened to carry.
//!
//! INVARIANT (#268): placement only ever *narrows* to a set of CPUs the process was already allowed,
//! and with `BOXON_CCD` unset or `off` no thread is touched and [`parallelism`] returns exactly
//! `std::thread::available_parallelism()`.

use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The environment variable that turns placement on.
pub const SPEC_VAR: &str = "BOXON_CCD";
/// The environment variable that picks the groups placed.
pub const GROUPS_VAR: &str = "BOXON_CCD_GROUPS";

/// A set of threads that is placed (or not) as one, so the two can be tested one at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// Threads that work *beside* the title and the renderer: the `DirectStorage` workers, the XMA
    /// decoder, shader translation (`vkback-xlate*`), pipeline compilation (`vkback-pipe*`) and the log writer.
    Offload,
    /// Threads on the frame's path that consume what title threads produce: `vkback-live`, `-decode`,
    /// `-slot*`, `-desc*`, `-list*`, `-rec*` and `-submit`. Moving them across the CCD boundary
    /// from the title can cost more than it saves, hence a switch of their own.
    Renderer,
}

/// What `BOXON_CCD` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spec {
    /// The variable is not set (or empty).
    Unset,
    /// `off`.
    Off,
    /// `auto`: the last L3 domain.
    Auto,
    /// A domain by index.
    Index(usize),
    /// An explicit processor mask (bit `i` = logical CPU `i`).
    Mask(u64),
}

/// The settings read from the environment (and what was wrong with them).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub spec: Spec,
    pub offload: bool,
    pub renderer: bool,
    /// Values that could not be read; any of them makes the plan inactive.
    pub problems: Vec<String>,
}

impl Config {
    /// The configuration from the process environment.
    pub fn from_env() -> Config {
        Config::from_lookup(|k| std::env::var(k).ok())
    }

    /// The configuration from any lookup (`boxon-core`'s environment, a test's map).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Config {
        let mut problems = Vec::new();
        let spec = match parse_spec(get(SPEC_VAR).as_deref()) {
            Ok(s) => s,
            Err(e) => {
                problems.push(format!("{SPEC_VAR}: {e}"));
                Spec::Off
            }
        };
        let (offload, renderer) = match parse_groups(get(GROUPS_VAR).as_deref()) {
            Ok(g) => g,
            Err(e) => {
                problems.push(format!("{GROUPS_VAR}: {e}"));
                (true, true)
            }
        };
        Config {
            spec,
            offload,
            renderer,
            problems,
        }
    }
}

/// Reads a `BOXON_CCD` value.
///
/// # Errors
/// A message naming what the value should have been.
pub fn parse_spec(raw: Option<&str>) -> Result<Spec, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Spec::Unset);
    };
    if s.eq_ignore_ascii_case("off") {
        return Ok(Spec::Off);
    }
    if s.eq_ignore_ascii_case("auto") {
        return Ok(Spec::Auto);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return match u64::from_str_radix(hex, 16) {
            Ok(0) => Err(format!("{s:?} is an empty mask")),
            Ok(m) => Ok(Spec::Mask(m)),
            Err(_) => Err(format!("{s:?} is not a hex mask (at most 64 CPUs)")),
        };
    }
    s.parse::<usize>()
        .map(Spec::Index)
        .map_err(|_| format!("{s:?} is not off, auto, a domain index or a 0x mask"))
}

/// Reads a `BOXON_CCD_GROUPS` value into `(offload, renderer)`.
///
/// # Errors
/// A message naming the accepted values.
pub fn parse_groups(raw: Option<&str>) -> Result<(bool, bool), String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((true, true));
    };
    match s.to_ascii_lowercase().as_str() {
        "all" => Ok((true, true)),
        "offload" => Ok((true, false)),
        "renderer" => Ok((false, true)),
        _ => Err(format!("{s:?} is not all, offload or renderer")),
    }
}

/// A CPU list as `sysfs` writes it (`0-5,12-17`), sorted and without repeats; `None` if it is not one.
pub fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b) = (
                    a.trim().parse::<usize>().ok()?,
                    b.trim().parse::<usize>().ok()?,
                );
                if a > b || b - a > 4096 {
                    return None;
                }
                cpus.extend(a..=b);
            }
            None => cpus.push(part.parse().ok()?),
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    (!cpus.is_empty()).then_some(cpus)
}

/// The inverse of [`parse_cpu_list`]: `[0,1,2,12]` as `0-2,12`.
pub fn format_cpu_list(cpus: &[usize]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < cpus.len() {
        let mut j = i;
        while j + 1 < cpus.len() && cpus[j + 1] == cpus[j] + 1 {
            j += 1;
        }
        if !out.is_empty() {
            out.push(',');
        }
        if j == i {
            out += &cpus[i].to_string()
        } else {
            out += &format!("{}-{}", cpus[i], cpus[j])
        }
        i = j + 1;
    }
    out
}

/// The logical CPUs a processor mask names (bit `i` = CPU `i`).
pub fn mask_cpus(mask: u64) -> Vec<usize> {
    (0..64).filter(|i| mask >> i & 1 == 1).collect()
}

/// L3 domains from the CPU lists the host reports: each sorted, repeats dropped, ordered by lowest CPU.
pub fn domains_from_lists(lists: impl IntoIterator<Item = Vec<usize>>) -> Vec<Vec<usize>> {
    let mut domains: Vec<Vec<usize>> = Vec::new();
    for mut l in lists {
        l.sort_unstable();
        l.dedup();
        if !l.is_empty() && !domains.contains(&l) {
            domains.push(l);
        }
    }
    domains.sort_by_key(|d| d[0]);
    domains
}

/// The L3 domains under a `sysfs` CPU directory (`/sys/devices/system/cpu`): for each `cpuN`, the
/// `shared_cpu_list` of its level-3 cache (`cache/index3` on x86). Empty if there is none.
pub fn read_l3_domains(root: &Path) -> Vec<Vec<usize>> {
    let mut lists = Vec::new();
    let Ok(cpus) = std::fs::read_dir(root) else {
        return lists;
    };
    for cpu in cpus.flatten() {
        let name = cpu.file_name().to_string_lossy().into_owned();
        if !name
            .strip_prefix("cpu")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        {
            continue;
        }
        let Ok(indexes) = std::fs::read_dir(cpu.path().join("cache")) else {
            continue;
        };
        for index in indexes.flatten() {
            let dir = index.path();
            let is_l3 = std::fs::read_to_string(dir.join("level")).is_ok_and(|l| l.trim() == "3");
            if is_l3
                && let Some(list) = std::fs::read_to_string(dir.join("shared_cpu_list"))
                    .ok()
                    .and_then(|t| parse_cpu_list(&t))
            {
                lists.push(list);
            }
        }
    }
    domains_from_lists(lists)
}

/// Why a plan places nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// `BOXON_CCD` is not set.
    Unset,
    /// `BOXON_CCD=off`.
    Off,
    /// A value could not be read (see [`Config::problems`]).
    Bad(String),
    /// `auto` or an index on a host with one L3 domain.
    SingleDomain,
    /// No L3 topology could be read.
    NoTopology,
    /// The domain or mask holds none of the CPUs the process may run on.
    OutsideAllowed,
    /// The domain or mask holds all of them: nothing to narrow.
    CoversAll,
}

/// Where the placed groups run (an active plan).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Active {
    /// The CPUs of the selected domain or mask, within the allowed ones.
    pub target: Vec<usize>,
    /// The CPUs the process was allowed before any placement: "no restriction".
    pub baseline: Vec<usize>,
    /// The domain chosen (`None` for an explicit mask).
    pub domain: Option<usize>,
    pub offload: bool,
    pub renderer: bool,
}

/// The outcome of [`plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Inactive(Why),
    Active(Active),
}

/// The decision, with the topology it was made from (for the log line).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub state: State,
    /// The L3 domains found, ordered by lowest CPU.
    pub domains: Vec<Vec<usize>>,
    /// The CPUs the process may run on.
    pub allowed: Vec<usize>,
}

/// Decides where the groups go, from the settings, the L3 `domains` and the `allowed` CPUs.
///
/// Pure: no environment, no system call. An empty `allowed` falls back to all CPUs of `domains`.
pub fn plan(config: &Config, domains: &[Vec<usize>], allowed: &[usize]) -> Plan {
    let mut allowed: Vec<usize> = allowed.to_vec();
    allowed.sort_unstable();
    allowed.dedup();
    if allowed.is_empty() {
        allowed = domains.iter().flatten().copied().collect();
        allowed.sort_unstable();
        allowed.dedup();
    }
    let domains = domains.to_vec();
    let inactive = |why: Why| Plan {
        state: State::Inactive(why),
        domains: domains.clone(),
        allowed: allowed.clone(),
    };
    if !config.problems.is_empty() {
        return inactive(Why::Bad(config.problems.join("; ")));
    }
    let (target, domain) = match config.spec {
        Spec::Unset => return inactive(Why::Unset),
        Spec::Off => return inactive(Why::Off),
        Spec::Mask(m) => (mask_cpus(m), None),
        Spec::Auto | Spec::Index(_) => {
            if domains.len() < 2 {
                return inactive(if domains.is_empty() {
                    Why::NoTopology
                } else {
                    Why::SingleDomain
                });
            }
            let at = match config.spec {
                Spec::Index(i) => i % domains.len(),
                _ => domains.len() - 1,
            };
            (domains[at].clone(), Some(at))
        }
    };
    if allowed.is_empty() {
        return inactive(Why::NoTopology);
    }
    let target: Vec<usize> = target.into_iter().filter(|c| allowed.contains(c)).collect();
    if target.is_empty() {
        return inactive(Why::OutsideAllowed);
    }
    if target == allowed {
        return inactive(Why::CoversAll);
    }
    Plan {
        state: State::Active(Active {
            target,
            baseline: allowed.clone(),
            domain,
            offload: config.offload,
            renderer: config.renderer,
        }),
        domains,
        allowed,
    }
}

impl Plan {
    /// The CPUs a thread of `group` must be set to, or `None` when nothing is placed. A group that
    /// is not selected gets the baseline, so it does not carry its creator's narrower mask.
    pub fn cpus_for(&self, group: Group) -> Option<&[usize]> {
        let State::Active(a) = &self.state else {
            return None;
        };
        let selected = match group {
            Group::Offload => a.offload,
            Group::Renderer => a.renderer,
        };
        Some(if selected { &a.target } else { &a.baseline })
    }

    /// How many CPUs a pool of `group` may size itself from, or `None` when nothing is placed
    /// (the caller keeps `available_parallelism()`).
    pub fn parallelism(&self, group: Group) -> Option<usize> {
        self.cpus_for(group).map(<[usize]>::len)
    }

    /// One line for the log, said once at startup, so an A/B run can verify it took effect.
    pub fn describe(&self) -> String {
        let doms = self
            .domains
            .iter()
            .map(|d| format_cpu_list(d))
            .collect::<Vec<_>>()
            .join(" | ");
        let topo = format!(
            "L3 domains {} [{}], allowed {}",
            self.domains.len(),
            doms,
            format_cpu_list(&self.allowed)
        );
        match &self.state {
            State::Active(a) => {
                let groups = match (a.offload, a.renderer) {
                    (true, true) => "offload+renderer",
                    (true, false) => "offload only",
                    _ => "renderer only",
                };
                let which = a
                    .domain
                    .map_or_else(|| "mask".to_owned(), |d| format!("domain {d}"));
                format!(
                    "ccd: placing {groups} on cpus {} ({which}, {} cpus; the other group and the title keep {} cpus); {topo}",
                    format_cpu_list(&a.target),
                    a.target.len(),
                    a.baseline.len(),
                )
            }
            State::Inactive(why) => {
                let why = match why {
                    Why::Unset => format!("{SPEC_VAR} unset"),
                    Why::Off => format!("{SPEC_VAR}=off"),
                    Why::Bad(m) => format!("ignored, {m}"),
                    Why::SingleDomain => "one L3 domain, nothing to separate".to_owned(),
                    Why::NoTopology => "no L3 topology found".to_owned(),
                    Why::OutsideAllowed => {
                        "the domain or mask holds none of the allowed cpus".to_owned()
                    }
                    Why::CoversAll => "the domain or mask holds all the allowed cpus".to_owned(),
                };
                format!("ccd: no placement ({why}); {topo}")
            }
        }
    }
}

/// How many threads [`pin`] has placed (for the log and tests).
static APPLIED: AtomicUsize = AtomicUsize::new(0);
static WARNED: AtomicBool = AtomicBool::new(false);

/// The number of threads placed so far.
pub fn applied() -> usize {
    APPLIED.load(Ordering::Relaxed)
}

/// The CPUs the calling thread may run on (Linux; empty elsewhere or on error).
pub fn allowed_cpus() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `set` is a zeroed `cpu_set_t` of the size passed; `sched_getaffinity(0, ..)` reads the calling thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) != 0 {
                return Vec::new();
            }
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&c| libc::CPU_ISSET(c, &set))
                .collect()
        }
    }
    #[cfg(not(target_os = "linux"))]
    Vec::new()
}

/// The CPU list on the `Cpus_allowed_list:` line of a `/proc/<pid>/status` text.
pub fn parse_status_allowed(text: &str) -> Option<Vec<usize>> {
    let line = text
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    parse_cpu_list(line.trim())
}

/// The CPUs the *process* may run on: the thread-group leader's mask (`/proc/self/status`), which
/// a title thread's own affinity call does not narrow; the calling thread's mask when that cannot
/// be read.
///
/// INVARIANT (#268): the plan's baseline is this, never the mask of whichever thread builds the plan
/// first. `vkback-live` is created lazily from a title thread that carries the title's own mask
/// (`0-13` on a 5900X under a Series profile), which cut the placed domain to its first six
/// logical CPUs (`6-11`, no SMT siblings) and packed every `vkback-*` thread onto them (U18).
pub fn process_allowed_cpus() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    if let Some(cpus) = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|t| parse_status_allowed(&t))
        .filter(|c| !c.is_empty())
    {
        return cpus;
    }
    allowed_cpus()
}

/// Sets the calling thread's affinity to `cpus` (Linux `sched_setaffinity`).
///
/// # Errors
/// The OS error, or `Unsupported` off Linux.
pub fn apply(cpus: &[usize]) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `set` is a zeroed `cpu_set_t` filled through the libc macros (CPUs past `CPU_SETSIZE` skipped);
        // `sched_setaffinity(0, ..)` sets the calling thread only.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for &c in cpus.iter().filter(|&&c| c < libc::CPU_SETSIZE as usize) {
                libc::CPU_SET(c, &mut set);
            }
            if libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) != 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpus;
        Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
    }
}

/// This host's plan, made once from the environment, `sysfs` and the process's allowed CPUs.
///
/// The baseline is the process's allowed CPUs ([`process_allowed_cpus`]), not the calling thread's mask,
/// so the first caller may be any thread, a title thread with a narrower mask included.
pub fn host() -> &'static Plan {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let domains = if cfg!(target_os = "linux") {
            read_l3_domains(Path::new("/sys/devices/system/cpu"))
        } else {
            Vec::new()
        };
        plan(&Config::from_env(), &domains, &process_allowed_cpus())
    })
}

/// Places the calling thread for `group` (call first thing in the thread body). A no-op when the
/// plan is inactive. A failure is reported once on stderr; the thread keeps its mask.
pub fn pin(group: Group) {
    let Some(cpus) = host().cpus_for(group) else {
        return;
    };
    match apply(cpus) {
        Ok(()) => {
            APPLIED.fetch_add(1, Ordering::Relaxed);
        }
        Err(e) if !WARNED.swap(true, Ordering::Relaxed) => {
            eprintln!(
                "ccd: sched_setaffinity to {} failed ({e}); threads keep their inherited mask",
                format_cpu_list(cpus)
            );
        }
        Err(_) => {}
    }
}

/// Wraps a thread body so it places the thread first: `Builder::spawn(ccd::placed(group, move || ..))`.
/// The body then never runs on its creator's mask (Linux threads inherit it).
pub fn placed<R>(group: Group, body: impl FnOnce() -> R) -> impl FnOnce() -> R {
    move || {
        pin(group);
        body()
    }
}

/// `std::thread::available_parallelism()` as a count, unless the plan is active, then the CPUs
/// of the domain `group` runs on: pools size themselves from the placement, not from the mask of the
/// thread that happens to create them (which Linux makes `available_parallelism()` follow).
pub fn parallelism(group: Group) -> Option<usize> {
    host().parallelism(group).or_else(|| {
        std::thread::available_parallelism()
            .ok()
            .map(std::num::NonZero::get)
    })
}

/// Calls `log` with [`Plan::describe`] the first time only.
pub fn announce(log: impl FnOnce(&str)) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        log(&host().describe());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_ccd() -> Vec<Vec<usize>> {
        domains_from_lists([
            parse_cpu_list("6-11,18-23").unwrap(),
            parse_cpu_list("0-5,12-17").unwrap(),
            parse_cpu_list("0-5,12-17").unwrap(),
        ])
    }

    fn all24() -> Vec<usize> {
        (0..24).collect()
    }

    fn cfg(spec: &str, groups: &str) -> Config {
        Config::from_lookup(|k| match k {
            SPEC_VAR => (!spec.is_empty()).then(|| spec.to_owned()),
            GROUPS_VAR => (!groups.is_empty()).then(|| groups.to_owned()),
            _ => None,
        })
    }

    #[test]
    fn parses_the_spec() {
        assert_eq!(parse_spec(None), Ok(Spec::Unset));
        assert_eq!(parse_spec(Some("  ")), Ok(Spec::Unset));
        assert_eq!(parse_spec(Some("off")), Ok(Spec::Off));
        assert_eq!(parse_spec(Some("OFF")), Ok(Spec::Off));
        assert_eq!(parse_spec(Some("auto")), Ok(Spec::Auto));
        // `0` is the first domain, not "off".
        assert_eq!(parse_spec(Some("0")), Ok(Spec::Index(0)));
        assert_eq!(parse_spec(Some("1")), Ok(Spec::Index(1)));
        assert_eq!(parse_spec(Some("0x00FC0FC0")), Ok(Spec::Mask(0x00FC_0FC0)));
        assert_eq!(parse_spec(Some("0X3")), Ok(Spec::Mask(3)));
        assert!(parse_spec(Some("0x0")).is_err());
        assert!(parse_spec(Some("0xzz")).is_err());
        assert!(parse_spec(Some("abc")).is_err());
        assert!(parse_spec(Some("-1")).is_err());
    }

    #[test]
    fn parses_the_groups() {
        assert_eq!(parse_groups(None), Ok((true, true)));
        assert_eq!(parse_groups(Some("all")), Ok((true, true)));
        assert_eq!(parse_groups(Some("offload")), Ok((true, false)));
        assert_eq!(parse_groups(Some("Renderer")), Ok((false, true)));
        assert!(parse_groups(Some("both")).is_err());
    }

    #[test]
    fn cpu_lists_round_trip() {
        assert_eq!(
            parse_cpu_list("0-5,12-17\n"),
            Some(vec![0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17])
        );
        assert_eq!(parse_cpu_list("3"), Some(vec![3]));
        assert_eq!(parse_cpu_list("2,0,2"), Some(vec![0, 2]));
        assert_eq!(parse_cpu_list(""), None);
        assert_eq!(parse_cpu_list("5-2"), None);
        assert_eq!(parse_cpu_list("a-b"), None);
        assert_eq!(
            format_cpu_list(&[0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]),
            "0-5,12-17"
        );
        assert_eq!(format_cpu_list(&[7]), "7");
        assert_eq!(format_cpu_list(&[]), "");
        assert_eq!(mask_cpus(0b1010), vec![1, 3]);
        assert_eq!(mask_cpus(0x00FC_0FC0).len(), 12);
    }

    #[test]
    fn l3_domains_are_read_from_sysfs() {
        // A 5900X: two L3 domains whose SMT siblings are n and n+12; each CPU also has L1/L2 entries that must not count.
        let dir = tempfile::tempdir().unwrap();
        let put = |cpu: usize, index: usize, level: &str, list: &str| {
            let d = dir.path().join(format!("cpu{cpu}/cache/index{index}"));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("level"), format!("{level}\n")).unwrap();
            std::fs::write(d.join("shared_cpu_list"), format!("{list}\n")).unwrap();
        };
        for cpu in 0..24 {
            let l3 = if cpu % 12 < 6 {
                "0-5,12-17"
            } else {
                "6-11,18-23"
            };
            put(cpu, 2, "2", &format!("{}", cpu % 12));
            put(cpu, 3, "3", l3);
        }
        std::fs::create_dir_all(dir.path().join("cpufreq")).unwrap();
        std::fs::write(dir.path().join("online"), "0-23\n").unwrap();
        let domains = read_l3_domains(dir.path());
        assert_eq!(domains, two_ccd());
        assert_eq!(domains[0][0], 0);
        assert_eq!(domains[1][0], 6);
        // No cache directory at all: no domains, no panic.
        assert!(read_l3_domains(&dir.path().join("missing")).is_empty());
    }

    #[test]
    fn auto_and_index_pick_a_domain() {
        let p = plan(&cfg("auto", ""), &two_ccd(), &all24());
        let State::Active(a) = &p.state else {
            panic!("{p:?}")
        };
        assert_eq!(a.domain, Some(1));
        assert_eq!(format_cpu_list(&a.target), "6-11,18-23");
        assert_eq!(a.baseline, all24());
        let p = plan(&cfg("0", ""), &two_ccd(), &all24());
        let State::Active(a) = &p.state else {
            panic!("{p:?}")
        };
        assert_eq!(format_cpu_list(&a.target), "0-5,12-17");
        // An index past the end wraps, as the Windows-side resolver always did.
        let p = plan(&cfg("3", ""), &two_ccd(), &all24());
        let State::Active(a) = &p.state else {
            panic!("{p:?}")
        };
        assert_eq!(a.domain, Some(1));
    }

    #[test]
    fn a_mask_is_explicit() {
        let p = plan(&cfg("0x00FC0FC0", ""), &two_ccd(), &all24());
        let State::Active(a) = &p.state else {
            panic!("{p:?}")
        };
        assert_eq!(a.domain, None);
        assert_eq!(format_cpu_list(&a.target), "6-11,18-23");
        // Honoured on a one-domain host too (it names its CPUs itself).
        let one = domains_from_lists([all24()]);
        assert!(matches!(
            plan(&cfg("0xF", ""), &one, &all24()).state,
            State::Active(_)
        ));
        // A mask outside the allowed CPUs, and one covering all of them, place nothing.
        let two_only: Vec<usize> = vec![0, 1];
        assert_eq!(
            plan(&cfg("0xF0", ""), &one, &two_only).state,
            State::Inactive(Why::OutsideAllowed)
        );
        assert_eq!(
            plan(&cfg("0xFFFFFF", ""), &one, &all24()).state,
            State::Inactive(Why::CoversAll)
        );
    }

    #[test]
    fn single_domain_and_no_topology_are_graceful_no_ops() {
        let one = domains_from_lists([all24()]);
        for spec in ["auto", "0", "1"] {
            let p = plan(&cfg(spec, ""), &one, &all24());
            assert_eq!(p.state, State::Inactive(Why::SingleDomain), "{spec}");
            assert_eq!(p.cpus_for(Group::Offload), None);
            assert_eq!(p.cpus_for(Group::Renderer), None);
            assert_eq!(p.parallelism(Group::Offload), None);
            assert!(p.describe().contains("one L3 domain"));
        }
        assert_eq!(
            plan(&cfg("auto", ""), &[], &all24()).state,
            State::Inactive(Why::NoTopology)
        );
    }

    #[test]
    fn unset_and_off_place_nothing() {
        for spec in ["", "off", "OFF"] {
            let p = plan(&cfg(spec, ""), &two_ccd(), &all24());
            assert!(
                matches!(p.state, State::Inactive(Why::Unset | Why::Off)),
                "{spec:?}"
            );
            assert_eq!(p.cpus_for(Group::Offload), None);
            assert_eq!(p.cpus_for(Group::Renderer), None);
            // The topology is still reported, so a run's log shows what was detected.
            assert!(
                p.describe().contains("0-5,12-17 | 6-11,18-23"),
                "{}",
                p.describe()
            );
        }
        assert_eq!(
            plan(&cfg("", ""), &two_ccd(), &all24()).state,
            State::Inactive(Why::Unset)
        );
        assert_eq!(
            plan(&cfg("off", ""), &two_ccd(), &all24()).state,
            State::Inactive(Why::Off)
        );
    }

    #[test]
    fn a_bad_value_is_reported_not_guessed() {
        let p = plan(&cfg("banana", ""), &two_ccd(), &all24());
        assert!(matches!(p.state, State::Inactive(Why::Bad(_))));
        assert!(p.describe().contains("ignored"));
        // A typo in the groups must not silently run the wrong experiment.
        let p = plan(&cfg("auto", "rendrer"), &two_ccd(), &all24());
        assert!(matches!(p.state, State::Inactive(Why::Bad(_))));
    }

    #[test]
    fn groups_select_target_or_baseline() {
        let both = plan(&cfg("auto", "all"), &two_ccd(), &all24());
        assert_eq!(both.cpus_for(Group::Offload).map(<[usize]>::len), Some(12));
        assert_eq!(both.cpus_for(Group::Renderer).map(<[usize]>::len), Some(12));
        let off_only = plan(&cfg("auto", "offload"), &two_ccd(), &all24());
        assert_eq!(
            off_only
                .cpus_for(Group::Offload)
                .map(format_cpu_list)
                .as_deref(),
            Some("6-11,18-23")
        );
        // The group not selected is set to "no restriction", explicitly.
        assert_eq!(off_only.cpus_for(Group::Renderer), Some(all24().as_slice()));
        assert_eq!(off_only.parallelism(Group::Renderer), Some(24));
        let rend_only = plan(&cfg("auto", "renderer"), &two_ccd(), &all24());
        assert_eq!(rend_only.cpus_for(Group::Offload), Some(all24().as_slice()));
        assert_eq!(rend_only.parallelism(Group::Renderer), Some(12));
        assert!(rend_only.describe().contains("renderer only"));
    }

    #[test]
    fn the_target_stays_inside_the_allowed_cpus() {
        // Started under `taskset -c 0-5,12-17`: asking for domain 1 finds none of it; domain 0 covers everything allowed.
        let allowed = parse_cpu_list("0-5,12-17").unwrap();
        assert_eq!(
            plan(&cfg("1", ""), &two_ccd(), &allowed).state,
            State::Inactive(Why::OutsideAllowed)
        );
        assert_eq!(
            plan(&cfg("0", ""), &two_ccd(), &allowed).state,
            State::Inactive(Why::CoversAll)
        );
        // Half of domain 1 allowed: the target is that half.
        let allowed = parse_cpu_list("0-5,6-8").unwrap();
        let p = plan(&cfg("1", ""), &two_ccd(), &allowed);
        let State::Active(a) = &p.state else {
            panic!("{p:?}")
        };
        assert_eq!(format_cpu_list(&a.target), "6-8");
    }

    #[test]
    fn describe_names_the_detected_masks_and_the_placement() {
        let line = plan(&cfg("auto", ""), &two_ccd(), &all24()).describe();
        assert!(
            line.contains("placing offload+renderer on cpus 6-11,18-23"),
            "{line}"
        );
        assert!(
            line.contains("L3 domains 2 [0-5,12-17 | 6-11,18-23]"),
            "{line}"
        );
    }

    #[test]
    fn the_status_line_gives_the_process_mask_not_a_threads_268() {
        let status =
            "Name:\tmain\nCpus_allowed:\tffffff\nCpus_allowed_list:\t0-23\nMems_allowed:\t1\n";
        assert_eq!(parse_status_allowed(status), Some((0..24).collect()));
        assert_eq!(parse_status_allowed("Name:\tx\n"), None);
        // With the process mask as the baseline, domain 1 keeps its SMT siblings (`6-11,18-23`),
        // where a title thread's `0-13` left only `6-11`.
        let p = plan(
            &cfg("auto", ""),
            &two_ccd(),
            &parse_status_allowed(status).unwrap(),
        );
        assert!(
            p.describe()
                .contains("placing offload+renderer on cpus 6-11,18-23")
        );
        let narrow = plan(
            &cfg("auto", ""),
            &two_ccd(),
            &parse_cpu_list("0-13").unwrap(),
        );
        assert!(narrow.describe().contains("cpus 6-11 "));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_round_trips_the_calling_threads_mask() {
        // Setting the mask a thread already has changes nothing and must succeed; run on a thread of its own.
        std::thread::spawn(|| {
            let before = allowed_cpus();
            assert!(!before.is_empty());
            apply(&before).unwrap();
            assert_eq!(allowed_cpus(), before);
            // Narrowing to one allowed CPU is seen by the next query of this thread only.
            apply(&before[..1]).unwrap();
            assert_eq!(allowed_cpus(), before[..1].to_vec());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn unplaced_pools_keep_available_parallelism() {
        // The test environment sets no BOXON_CCD: the answer is the standard library's, exactly.
        if std::env::var_os(SPEC_VAR).is_none() {
            assert_eq!(
                parallelism(Group::Offload),
                std::thread::available_parallelism()
                    .ok()
                    .map(std::num::NonZero::get)
            );
        }
    }
}
