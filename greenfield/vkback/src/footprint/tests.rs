//! Counter math, the parsers and the sampler of `footprint.rs`, on synthetic samples (no process, no GPU).
use super::*;
use std::collections::VecDeque;
use std::time::Instant;

const MB: u64 = 1 << 20;

/// A source that returns the queued samples in order, then repeats the last.
struct Script(
    VecDeque<Result<ProcMem, String>>,
    Option<Result<ProcMem, String>>,
);

impl Script {
    fn new(v: Vec<Result<ProcMem, String>>) -> Box<Script> {
        Box::new(Script(v.into(), None))
    }
}

impl MemSource for Script {
    fn sample(&mut self) -> Result<ProcMem, String> {
        if let Some(n) = self.0.pop_front() {
            self.1 = Some(n);
        }
        self.1.clone().expect("a scripted sample")
    }
}

fn mem(rss: u64, private: u64) -> ProcMem {
    ProcMem {
        rss: rss * MB,
        pss: Some(rss * MB / 2),
        private: private * MB,
        peak_rss: rss * MB,
    }
}

#[test]
fn the_interval_is_off_unless_it_is_a_sane_number_of_seconds() {
    assert_eq!(interval_from(None), None);
    assert_eq!(interval_from(Some("")), None);
    assert_eq!(interval_from(Some("0")), None);
    assert_eq!(interval_from(Some("soon")), None);
    assert_eq!(interval_from(Some("3601")), None);
    assert_eq!(interval_from(Some(" 5 ")), Some(Duration::from_secs(5)));
    assert_eq!(interval_from(Some("3600")), Some(Duration::from_secs(3600)));
}

#[test]
fn deltas_are_signed_megabytes() {
    assert_eq!(delta_mb(10 * MB, 4 * MB), "+6.0 MB");
    assert_eq!(delta_mb(4 * MB, 10 * MB), "-6.0 MB");
    assert_eq!(delta_mb(MB + MB / 2, 0), "+1.5 MB");
    assert_eq!(delta_mb(0, 0), "+0.0 MB");
}

#[test]
fn named_sums_the_heap_buckets_and_leaves_staging_out() {
    let b = Buckets {
        containers: 100,
        code_unwritten: 20,
        sqlite: 3,
        writer_queue: 4,
        pipeline_cache: 5,
        staging: 192 * MB,
        interfaces_n: 9,
        ..Default::default()
    };
    assert_eq!(b.named(), 132);
}

#[test]
fn peaks_first_and_warm_baseline_follow_the_samples() {
    let mut f = Footprint::new(Script::new(vec![
        Ok(mem(1000, 800)),
        Ok(mem(3000, 2500)),
        Ok(mem(2000, 1700)),
    ]));
    let b0 = Buckets {
        containers: 300 * MB,
        containers_n: 5,
        ..Default::default()
    };
    let s0 = f.observe(b0).unwrap();
    let s1 = f
        .observe(Buckets {
            containers: 100 * MB,
            ..b0
        })
        .unwrap();
    f.mark_warm(s1);
    let s2 = f
        .observe(Buckets {
            containers: 0,
            ..b0
        })
        .unwrap();
    assert_eq!((f.samples(), f.errors()), (3, 0));
    assert_eq!((f.peak_rss(), f.peak_private()), (3000 * MB, 2500 * MB));
    // The first sample is never overwritten, nor is the warm baseline by a later mark.
    f.mark_warm(s2);
    let line = f.line(&s2);
    assert!(line.contains("rss 2000.0 MB (peak 3000.0 MB)"), "{line}");
    assert!(
        line.contains("private 1700.0 MB (peak 2500.0 MB)"),
        "{line}"
    );
    assert!(
        line.contains("since start: rss +1000.0 MB, private +900.0 MB, containers -300.0 MB"),
        "{line}"
    );
    assert!(
        line.contains("since warm-up end: rss -1000.0 MB, private -800.0 MB, containers -100.0 MB"),
        "{line}"
    );
    // `named` 0 (containers 0): unnamed is the whole private memory.
    assert!(
        line.contains("named 0.0 MB") && line.contains("unnamed 1700.0 MB"),
        "{line}"
    );
    // The first sample's own line has nothing to compare against.
    assert!(!f.line(&s0).contains("since start"));
}

#[test]
fn unnamed_never_underflows_when_buckets_exceed_the_process() {
    let mut f = Footprint::new(Script::new(vec![Ok(mem(10, 10))]));
    let s = f
        .observe(Buckets {
            containers: 50 * MB,
            ..Default::default()
        })
        .unwrap();
    assert!(f.line(&s).contains("unnamed 0.0 MB"));
}

#[test]
fn a_failing_source_is_counted_and_reported_not_fatal() {
    let mut f = Footprint::new(Script::new(vec![Err("no /proc".into()), Ok(mem(5, 4))]));
    assert!(f.observe(Buckets::default()).is_none());
    assert!(f.problems().contains("1 samples failed (first: no /proc)"));
    assert!(f.observe(Buckets::default()).is_some());
    assert_eq!((f.samples(), f.errors()), (1, 1));
}

const ROLLUP: &str = "00400000-7ffd1234f000 ---p 00000000 00:00 0                  [rollup]\n\
Rss:             2048000 kB\n\
Pss:             1500000 kB\n\
Pss_Dirty:       1400000 kB\n\
Shared_Clean:     300000 kB\n\
Shared_Dirty:      10000 kB\n\
Private_Clean:    200000 kB\n\
Private_Dirty:   1538000 kB\n\
Swap:                  0 kB\n";
const STATUS: &str = "Name:\twine64\nVmPeak:\t 9000000 kB\nVmHWM:\t 2500000 kB\nVmRSS:\t 2048000 kB\nRssAnon:\t 1700000 kB\nRssFile:\t 348000 kB\n";

#[test]
fn smaps_rollup_and_status_parse_into_bytes() {
    let m = parse_linux(Some(ROLLUP), STATUS).unwrap();
    assert_eq!(m.rss, 2_048_000 * 1024);
    assert_eq!(m.pss, Some(1_500_000 * 1024));
    assert_eq!(m.private, (200_000 + 1_538_000) * 1024);
    assert_eq!(m.peak_rss, 2_500_000 * 1024);
}

#[test]
fn without_a_rollup_status_stands_in() {
    let m = parse_linux(None, STATUS).unwrap();
    assert_eq!(
        (m.rss, m.pss, m.private),
        (2_048_000 * 1024, None, 1_700_000 * 1024)
    );
    // A rollup that has no Rss line is not trusted either.
    assert_eq!(parse_linux(Some("garbage"), STATUS).unwrap(), m);
    assert!(
        parse_linux(None, "Name:\tx\n")
            .unwrap_err()
            .contains("VmRSS")
    );
}

#[test]
fn the_system_source_reads_this_process() {
    let m = SystemSource
        .sample()
        .expect("the platform's memory counters");
    assert!(m.rss > 0 && m.private > 0, "{m:?}");
}

#[test]
fn the_sampler_queues_lines_bounded_and_takes_the_warm_baseline_once() {
    let src = Script::new((1..=3).map(|i| Ok(mem(1000 * i, 800 * i))).collect());
    let held = Arc::new(AtomicU64::new(300 * MB));
    let h2 = held.clone();
    let s = Sampler::new(
        src,
        Box::new(move || Buckets {
            containers: h2.load(Relaxed),
            ..Default::default()
        }),
    );
    s.tick();
    s.mark_warm_done();
    held.store(0, Relaxed);
    s.tick();
    s.tick();
    let lines = s.drain();
    assert_eq!(lines.len(), 3);
    assert!(!lines[0].contains("warm-up ended"));
    assert!(
        lines[1].contains("warm-up ended: baseline taken")
            && lines[1].contains("since start: rss +1000.0 MB"),
        "{}",
        lines[1]
    );
    assert!(
        lines[2].contains("since warm-up end: rss +1000.0 MB")
            && lines[2].contains("containers +0.0 MB"),
        "{}",
        lines[2]
    );
    assert!(!lines[2].contains("baseline taken"));
    assert!(s.drain().is_empty());
    assert_eq!(s.peaks(), (3000 * MB, 2400 * MB));
    // The queue is bounded: the oldest lines go.
    for _ in 0..QUEUE_LINES + 5 {
        s.tick();
    }
    assert_eq!(s.drain().len(), QUEUE_LINES);
}

#[test]
fn the_sampler_thread_ends_with_its_last_handle() {
    let s = Sampler::spawn(
        Duration::from_millis(5),
        Script::new(vec![Ok(mem(1, 1))]),
        Box::new(Buckets::default),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while s.drain().is_empty() {
        assert!(Instant::now() < deadline, "the thread never sampled");
        std::thread::sleep(Duration::from_millis(5));
    }
    let weak = Arc::downgrade(&s);
    drop(s);
    let deadline = Instant::now() + Duration::from_secs(10);
    while weak.strong_count() > 0 {
        assert!(
            Instant::now() < deadline,
            "the thread kept the sampler alive"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}
