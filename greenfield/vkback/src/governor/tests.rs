//! Offline simulated-workload tests of the #211 governor core: spikes, sustained overloads,
//! CPU- vs GPU-bound attribution, deadband and hysteresis stability, floors, determinism and
//! convergence bounds. No clocks or devices: every trace is synthetic and seeded.

use super::*;

/// 60 fps budget, ms.
const T60: f32 = 1000.0 / 60.0;

/// Seeded xorshift64* in `[0, 1)`, so noisy traces are reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn gpu(frame_ms: f32) -> FrameSample {
    FrameSample {
        frame_ms,
        cpu_ms: frame_ms * 0.3,
        ..FrameSample::default()
    }
}

fn cpu_bound(frame_ms: f32) -> FrameSample {
    FrameSample {
        frame_ms,
        cpu_ms: frame_ms * 0.9,
        ..FrameSample::default()
    }
}

/// Runs `samples`, asserting the per-tick postconditions, and returns every decision.
fn run(g: &mut Governor, samples: impl IntoIterator<Item = FrameSample>) -> Vec<GovernorDecision> {
    let (lo, hi) = g.scale_bounds();
    let mut prev = g.current();
    let mut out = Vec::new();
    for s in samples {
        let d = g.tick(s);
        if let (Some(a), Some(b)) = (prev.scale, d.scale) {
            let ia = SCALE_STEPS.iter().position(|&x| x == a).unwrap();
            let ib = SCALE_STEPS.iter().position(|&x| x == b).unwrap();
            assert!(
                ia.abs_diff(ib) <= 1,
                "step larger than one entry: {a} -> {b}"
            );
            assert!((lo..=hi).contains(&b), "scale {b} outside [{lo}, {hi}]");
            assert!(b >= SCALE_FLOOR);
        }
        assert!(d.refresh_mb >= REFRESH_LADDER[0].min(g.config().base_refresh_mb));
        assert!(d.mip_drop <= g.config().base_mip_drop.max(MIP_DROP_DYNAMIC_MAX));
        prev = d;
        out.push(d);
    }
    out
}

fn scale_changes(ds: &[GovernorDecision]) -> Vec<(usize, f32, f32)> {
    ds.iter()
        .enumerate()
        .filter_map(|(i, d)| d.scale_step.map(|(a, b)| (i, a, b)))
        .collect()
}

/// Closed-loop plant: CPU cost fixed, GPU cost proportional to pixel count (`scale^2`).
fn plant(cpu_ms: f32, gpu_full_ms: f32, scale: f32, noise: f32) -> FrameSample {
    let gpu_ms = gpu_full_ms * scale * scale;
    FrameSample {
        frame_ms: cpu_ms.max(gpu_ms) + noise,
        cpu_ms,
        ..FrameSample::default()
    }
}

#[test]
fn trimmed_mean_drops_tenths_at_each_end() {
    let mut v = vec![14.0_f32; 45];
    v[7] = 250.0;
    v[30] = 1.0;
    assert_eq!(trimmed_mean(&v), Some(14.0));
    let mut f = vec![14.0_f32; 12];
    f[3] = 250.0;
    assert_eq!(trimmed_mean(&f), Some(14.0));
    assert_eq!(trimmed_mean(&[]), None);
}

#[test]
fn single_250ms_spike_in_steady_14ms_frames_does_not_step_down() {
    let mut g = Governor::new(GovernorConfig::default());
    let trace = (0..400).map(|i| gpu(if i == 200 { 250.0 } else { 14.0 }));
    let ds = run(&mut g, trace);
    assert!(scale_changes(&ds).is_empty());
    assert!(ds.iter().all(|d| d.scale == Some(1.0)));
}

#[test]
fn periodic_spikes_do_not_step_down() {
    // One 250 ms hitch every 20 frames: a 12-frame window holds at most one, and trimming drops it.
    let mut g = Governor::new(GovernorConfig::default());
    let ds = run(
        &mut g,
        (0..2000).map(|i| gpu(if i % 20 == 7 { 250.0 } else { 14.0 })),
    );
    assert!(scale_changes(&ds).is_empty());
}

#[test]
fn sustained_gpu_overload_steps_down_monotonically_to_the_floor_and_couples_rcas() {
    let mut g = Governor::new(GovernorConfig::default());
    let ds = run(&mut g, (0..400).map(|_| gpu(1.2 * T60)));
    let steps = scale_changes(&ds);
    assert_eq!(steps.len(), SCALE_STEPS.len() - 1);
    for (k, &(i, a, b)) in steps.iter().enumerate() {
        assert!(b < a, "monotonic down");
        // The frame that fills the fast window is the first GPU-bound one; a step lands on the
        // SUSTAIN_DOWN-th, then every SUSTAIN_DOWN frames.
        assert_eq!(i, WINDOW_FAST - 2 + SUSTAIN_DOWN as usize * (k + 1));
        assert_eq!(ds[i].sharpen, coupled_sharpen(0.0, b));
    }
    let last = ds.last().unwrap();
    assert_eq!(last.scale, Some(SCALE_FLOOR));
    assert_eq!(last.bound, Bound::Gpu);
    assert!((last.sharpen - 0.264).abs() < 1e-4);
    // Convergence bound: full -> floor in WINDOW_FAST + 7 * SUSTAIN_DOWN frames.
    assert!(steps.last().unwrap().0 < WINDOW_FAST + 7 * SUSTAIN_DOWN as usize);
}

#[test]
fn rcas_coupling_matches_the_issue_formula_and_never_cuts_the_user_setting() {
    assert_eq!(coupled_sharpen(0.0, 1.0), 0.0);
    assert!((coupled_sharpen(0.0, 0.8) - 0.16).abs() < 1e-5);
    assert!((coupled_sharpen(0.2, 0.75) - 0.4).abs() < 1e-5);
    assert_eq!(coupled_sharpen(0.3, 0.67), SHARPEN_MAX);
    assert_eq!(coupled_sharpen(0.8, 0.67), 0.8);
    assert_eq!(coupled_sharpen(f32::NAN, 0.67), coupled_sharpen(0.0, 0.67));
    let mut prev = 0.0;
    for &s in SCALE_STEPS.iter().rev() {
        let sh = coupled_sharpen(0.0, s);
        assert!(sh >= prev && sh <= SHARPEN_MAX);
        prev = sh;
    }
}

#[test]
fn cpu_bound_overload_keeps_scale_and_throttles_the_detile_budget() {
    let cfg = GovernorConfig {
        base_refresh_mb: 128,
        ..GovernorConfig::default()
    };
    let mut g = Governor::new(cfg);
    let trace = (0..600).map(|_| FrameSample {
        stream_backlog: 40,
        ..cpu_bound(1.3 * T60)
    });
    let ds = run(&mut g, trace);
    assert!(
        scale_changes(&ds).is_empty(),
        "rule 17: CPU-bound must not drop the scale"
    );
    assert!(ds[WINDOW_FAST..].iter().all(|d| d.bound == Bound::Cpu));
    let steps: Vec<_> = ds.iter().filter_map(|d| d.refresh_step).collect();
    assert_eq!(steps, vec![(128, 64), (64, 32)]);
    assert_eq!(ds.last().unwrap().refresh_mb, 32, "floor holds");
    // Rate limit: changes are at least DETILE_DWELL frames apart.
    let at: Vec<_> = ds
        .iter()
        .enumerate()
        .filter(|(_, d)| d.refresh_step.is_some())
        .map(|(i, _)| i)
        .collect();
    assert!(at.windows(2).all(|w| w[1] - w[0] >= DETILE_DWELL as usize));
}

#[test]
fn detile_bursts_with_headroom_and_returns_to_baseline_when_drained() {
    let mut g = Governor::new(GovernorConfig {
        base_refresh_mb: 128,
        ..GovernorConfig::default()
    });
    let mut trace: Vec<_> = (0..100)
        .map(|_| FrameSample {
            stream_backlog: 5,
            ..gpu(10.0)
        })
        .collect();
    trace.extend((0..20).map(|_| gpu(10.0)));
    let ds = run(&mut g, trace);
    assert_eq!(ds[WINDOW_FAST - 1].refresh_step, Some((128, 256)));
    assert_eq!(ds[99].refresh_mb, 256);
    assert_eq!(ds[100].refresh_step, Some((256, 128)));
    assert!(ds[100..].iter().all(|d| d.refresh_mb == 128));
}

#[test]
fn detile_floor_respects_a_lower_user_baseline() {
    let mut g = Governor::new(GovernorConfig {
        base_refresh_mb: 16,
        ..GovernorConfig::default()
    });
    let ds = run(
        &mut g,
        (0..200).map(|_| FrameSample {
            stream_backlog: 9,
            ..cpu_bound(30.0)
        }),
    );
    assert!(ds.iter().all(|d| d.refresh_mb == 16));
}

#[test]
fn deadband_and_noise_produce_zero_scale_changes() {
    // Sinusoid spanning most of the deadband.
    let mut g = Governor::new(GovernorConfig {
        initial_scale: 0.85,
        ..GovernorConfig::default()
    });
    let lo = HEADROOM * T60;
    let hi = OVERLOAD * T60;
    let mid = 0.5 * (lo + hi);
    let amp = 0.45 * (hi - lo);
    let sine = (0..6000).map(|i| gpu(mid + amp * (i as f32 * 0.07).sin()));
    assert!(scale_changes(&run(&mut g, sine)).is_empty());
    // Seeded noise inside the deadband plus rare outliers on both sides.
    let mut g = Governor::new(GovernorConfig {
        initial_scale: 0.85,
        ..GovernorConfig::default()
    });
    let mut rng = Rng(0x2110_0211);
    let noisy = (0..6000).map(|i| {
        let base = lo + 0.05 * T60 + rng.next() * (hi - lo - 0.1 * T60);
        gpu(match i % 97 {
            0 => 200.0,
            50 => 2.0,
            _ => base,
        })
    });
    assert!(scale_changes(&run(&mut g, noisy)).is_empty());
}

#[test]
fn recovery_is_asymmetric_and_waits_sustain_up_frames() {
    let mut g = Governor::new(GovernorConfig {
        initial_scale: 0.8,
        ..GovernorConfig::default()
    });
    let ds = run(
        &mut g,
        (0..WINDOW_SLOW + 3 * SUSTAIN_UP as usize).map(|_| gpu(0.7 * T60)),
    );
    let steps = scale_changes(&ds);
    assert_eq!(steps.len(), 3);
    for (k, &(i, a, b)) in steps.iter().enumerate() {
        assert!(b > a);
        assert_eq!(i, WINDOW_SLOW - 2 + SUSTAIN_UP as usize * (k + 1));
    }
    assert_eq!(ds.last().unwrap().scale, Some(0.95));
}

#[test]
fn recovers_after_a_transient_overload_and_stops_at_max_scale() {
    let mut g = Governor::new(GovernorConfig::default());
    let mut trace: Vec<_> = (0..40).map(|_| gpu(2.0 * T60)).collect();
    trace.extend((0..1200).map(|_| gpu(10.0)));
    let ds = run(&mut g, trace);
    let steps = scale_changes(&ds);
    let downs = steps.iter().filter(|s| s.2 < s.1).count();
    let ups = steps.iter().filter(|s| s.2 > s.1).count();
    assert!(downs >= 1);
    assert_eq!(downs, ups, "returns to where it started");
    assert_eq!(ds.last().unwrap().scale, Some(1.0));
    // Every down-step comes before every up-step: no ping-pong.
    let last_down = steps.iter().rposition(|s| s.2 < s.1).unwrap();
    assert!(steps[..=last_down].iter().all(|s| s.2 < s.1));
}

#[test]
fn closed_loop_plant_converges_without_a_limit_cycle() {
    for (seed, gpu_full) in [(1u64, 22.0_f32), (2, 26.0), (3, 19.0), (4, 30.0)] {
        let mut g = Governor::new(GovernorConfig::default());
        let mut rng = Rng(seed);
        let mut ds = Vec::new();
        let mut scale = 1.0;
        for _ in 0..20_000 {
            let noise = (rng.next() - 0.5) * 0.6;
            let d = run(&mut g, [plant(5.0, gpu_full, scale, noise)])
                .pop()
                .unwrap();
            scale = d.scale.unwrap();
            ds.push(d);
        }
        let steps = scale_changes(&ds);
        let reversals = steps
            .windows(2)
            .filter(|w| (w[0].2 < w[0].1) != (w[1].2 < w[1].1))
            .count();
        assert!(reversals <= 1, "gpu {gpu_full}: limit cycle {steps:?}");
        let settled = steps.last().map_or(0, |s| s.0);
        assert!(settled < 2_000, "gpu {gpu_full}: settles late at {settled}");
        let f = plant(5.0, gpu_full, scale, 0.0).frame_ms;
        assert!(
            f <= OVERLOAD * T60 || scale == SCALE_FLOOR,
            "gpu {gpu_full}: ends over budget"
        );
    }
}

#[test]
fn cpu_ceiling_masking_a_gpu_load_never_drops_the_scale() {
    // `max(A, B)`: CPU 20 ms, GPU 12 ms; the frame is CPU-bound and over budget.
    let mut g = Governor::new(GovernorConfig::default());
    let ds = run(&mut g, (0..1000).map(|_| plant(20.0, 12.0, 1.0, 0.0)));
    assert!(scale_changes(&ds).is_empty());
    assert_eq!(ds.last().unwrap().bound, Bound::Cpu);
}

#[test]
fn vram_hysteresis_engages_releases_and_never_chatters() {
    let budget = 1_000_000;
    let at = |r: f64| FrameSample {
        vram_used: (r * budget as f64) as u64,
        vram_budget: budget,
        ..gpu(14.0)
    };
    let mut g = Governor::new(GovernorConfig::default());
    // Hovering around the engage threshold: the count keeps resetting (ends on 0.91).
    let ds = run(
        &mut g,
        (0..2001).map(|i| at(if i % 2 == 0 { 0.91 } else { 0.93 })),
    );
    assert!(ds.iter().all(|d| d.mip_drop == 0));
    // Sustained pressure engages after exactly VRAM_ENGAGE_FRAMES.
    let ds = run(&mut g, (0..20).map(|_| at(0.95)));
    assert_eq!(
        ds[VRAM_ENGAGE_FRAMES as usize - 1].mip_drop_step,
        Some((0, 1))
    );
    // Between the thresholds, and hovering around the release one: it stays engaged.
    let ds = run(&mut g, (0..1000).map(|_| at(0.87)));
    assert!(ds.iter().all(|d| d.mip_drop == 1));
    let ds = run(
        &mut g,
        (0..2000).map(|i| at(if i % 2 == 0 { 0.81 } else { 0.83 })),
    );
    assert!(ds.iter().all(|d| d.mip_drop == 1));
    // Sustained headroom releases after exactly VRAM_RELEASE_FRAMES.
    let ds = run(&mut g, (0..300).map(|_| at(0.5)));
    assert_eq!(
        ds[VRAM_RELEASE_FRAMES as usize - 1].mip_drop_step,
        Some((1, 0))
    );
    // Unknown budget changes nothing.
    let ds = run(
        &mut g,
        (0..50).map(|_| FrameSample {
            vram_used: 10,
            ..gpu(14.0)
        }),
    );
    assert!(
        ds.iter()
            .all(|d| d.mip_drop == 0 && d.mip_drop_step.is_none())
    );
}

#[test]
fn vram_guard_keeps_a_higher_user_mip_drop() {
    let mut g = Governor::new(GovernorConfig {
        base_mip_drop: 2,
        ..GovernorConfig::default()
    });
    let s = FrameSample {
        vram_used: 99,
        vram_budget: 100,
        ..gpu(14.0)
    };
    let ds = run(&mut g, (0..30).map(|_| s));
    assert!(
        ds.iter()
            .all(|d| d.mip_drop == 2 && d.mip_drop_step.is_none())
    );
}

#[test]
fn config_floor_and_bounds_are_enforced() {
    let g = Governor::new(GovernorConfig {
        min_scale: 0.5,
        ..GovernorConfig::default()
    });
    assert_eq!(g.scale_bounds(), (SCALE_FLOOR, 1.0));
    let g = Governor::new(GovernorConfig {
        min_scale: f32::NAN,
        max_scale: f32::INFINITY,
        ..GovernorConfig::default()
    });
    assert_eq!(g.scale_bounds(), (SCALE_FLOOR, 1.0));
    let g = Governor::new(GovernorConfig {
        min_scale: 0.72,
        max_scale: 0.93,
        ..GovernorConfig::default()
    });
    assert_eq!(g.scale_bounds(), (0.75, 0.90));
    assert_eq!(g.current().scale, Some(0.90), "initial 1.0 clamps to max");
    let g = Governor::new(GovernorConfig {
        min_scale: 0.95,
        max_scale: 0.8,
        ..GovernorConfig::default()
    });
    assert_eq!(g.scale_bounds(), (0.95, 0.95));
    let g = Governor::new(GovernorConfig {
        initial_scale: 0.3,
        ..GovernorConfig::default()
    });
    assert_eq!(g.current().scale, Some(SCALE_FLOOR));
    // A user max under the floor still cannot push the scale below it.
    let mut g = Governor::new(GovernorConfig {
        max_scale: 0.5,
        ..GovernorConfig::default()
    });
    assert_eq!(g.scale_bounds(), (SCALE_FLOOR, SCALE_FLOOR));
    let ds = run(&mut g, (0..300).map(|_| gpu(3.0 * T60)));
    assert!(ds.iter().all(|d| d.scale == Some(SCALE_FLOOR)));
    assert_eq!(
        GovernorConfig {
            target_fps: 0,
            ..GovernorConfig::default()
        }
        .target_ms(),
        1000.0
    );
    assert!(
        (GovernorConfig {
            target_fps: 30,
            ..GovernorConfig::default()
        }
        .target_ms()
            - 33.333)
            .abs()
            < 1e-2
    );
}

#[test]
fn without_a_scale_hook_only_detile_and_vram_act() {
    let cfg = GovernorConfig {
        scale_hook: false,
        base_sharpen: 0.3,
        ..GovernorConfig::default()
    };
    let mut g = Governor::new(cfg);
    let trace = (0..300).map(|_| FrameSample {
        stream_backlog: 3,
        vram_used: 95,
        vram_budget: 100,
        ..gpu(2.0 * T60)
    });
    let ds = run(&mut g, trace);
    assert!(
        ds.iter()
            .all(|d| d.scale.is_none() && d.scale_step.is_none() && d.sharpen == 0.3)
    );
    assert!(ds.iter().any(|d| d.refresh_step.is_some()));
    assert_eq!(ds.last().unwrap().mip_drop, 1);
}

#[test]
fn invalid_samples_are_dropped_without_touching_state() {
    let mut g = Governor::new(GovernorConfig::default());
    run(&mut g, (0..20).map(|_| gpu(1.2 * T60)));
    let before = format!("{g:?}");
    for f in [f32::NAN, f32::INFINITY, -3.0, 0.0] {
        let d = g.tick(gpu(f));
        assert_eq!(d.bound, Bound::Warmup);
        assert!(d.scale_step.is_none() && d.refresh_step.is_none() && d.mip_drop_step.is_none());
    }
    assert_eq!(format!("{g:?}"), before);
    // A non-finite CPU time counts as zero CPU, not as a dropped frame.
    let d = g.tick(FrameSample {
        frame_ms: 14.0,
        cpu_ms: f32::NAN,
        ..FrameSample::default()
    });
    assert_ne!(d.bound, Bound::Warmup);
}

#[test]
fn same_input_gives_the_same_output() {
    let trace: Vec<_> = {
        let mut rng = Rng(0xB0C5_0211);
        (0..5000)
            .map(|i| FrameSample {
                frame_ms: 8.0 + rng.next() * 20.0,
                cpu_ms: rng.next() * 15.0,
                stream_backlog: (i / 300 % 2) as u32 * 7,
                vram_used: (rng.next() * 1000.0) as u64,
                vram_budget: 1000,
            })
            .collect()
    };
    let a = run(
        &mut Governor::new(GovernorConfig::default()),
        trace.iter().copied(),
    );
    let b = run(
        &mut Governor::new(GovernorConfig::default()),
        trace.iter().copied(),
    );
    assert_eq!(a, b);
}

#[test]
fn a_lagging_slow_window_never_steps_the_scale_up_into_an_overload() {
    // Regression (#211): 110 frames of recovery count, then a GPU overload. The slow window
    // still reads headroom for ~10 frames after the jump while the fast window is already
    // over budget; the scale must not step up there (it used to step 0.95 -> 1.0 at frame 163
    // with the fast window at 1.7 T, then back down 15 frames later).
    let mut g = Governor::new(GovernorConfig {
        initial_scale: 0.95,
        ..GovernorConfig::default()
    });
    let mut trace: Vec<_> = (0..WINDOW_SLOW + 110).map(|_| gpu(10.0)).collect();
    trace.extend((0..60).map(|_| gpu(2.0 * T60)));
    let ds = run(&mut g, trace);
    assert!(
        ds.iter()
            .filter(|d| matches!(d.bound, Bound::Gpu | Bound::Cpu))
            .any(|d| d.slow_ms.is_some_and(|m| m < HEADROOM * T60)),
        "the trace must reach the lagging-slow-window state it guards"
    );
    for (i, d) in ds.iter().enumerate() {
        if let Some((a, b)) = d.scale_step {
            assert!(
                b < a || d.bound == Bound::Within,
                "frame {i}: stepped up {a} -> {b} while {:?}",
                d.bound
            );
        }
    }
    let steps = scale_changes(&ds);
    assert!(
        !steps.is_empty() && steps.iter().all(|s| s.2 < s.1),
        "{steps:?}"
    );
    // Same for a CPU-bound overload, which must also neither step down (rule 17) nor up.
    let mut g = Governor::new(GovernorConfig {
        initial_scale: 0.95,
        ..GovernorConfig::default()
    });
    let mut trace: Vec<_> = (0..WINDOW_SLOW + 110).map(|_| gpu(10.0)).collect();
    trace.extend((0..60).map(|_| cpu_bound(2.0 * T60)));
    assert!(scale_changes(&run(&mut g, trace)).is_empty());
}

#[test]
fn outlier_trim_is_what_keeps_spikes_from_moving_the_scale() {
    // One 250 ms spike every WINDOW_FAST frames puts exactly one spike in every fast window
    // and at most four in every slow one, so an untrimmed mean would read 1.7 T (fast) and
    // over 0.84 T (slow) on every frame. Only the p10..p90 trim keeps the scale still; the
    // spike tests above would pass without it (one spike lasts under SUSTAIN_DOWN frames).
    let spiky =
        |base: f32| (0..3000).map(move |i| gpu(if i % WINDOW_FAST == 5 { 250.0 } else { base }));
    let mut g = Governor::new(GovernorConfig::default());
    let ds = run(&mut g, spiky(14.0));
    assert!(scale_changes(&ds).is_empty());
    assert!(ds[WINDOW_FAST..].iter().all(|d| d.bound == Bound::Within));
    // And headroom with the same spikes still recovers along the slow window.
    let mut g = Governor::new(GovernorConfig {
        initial_scale: 0.85,
        ..GovernorConfig::default()
    });
    let ds = run(&mut g, spiky(10.0));
    let steps = scale_changes(&ds);
    assert_eq!(steps.len(), 3, "{steps:?}");
    assert!(steps.iter().all(|s| s.2 > s.1));
    assert_eq!(ds.last().unwrap().scale, Some(1.0));
}
