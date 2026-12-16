//! The present step of [`Live`] (moved out of live.rs to keep it under the rule-4 line limit, 2026-11-29).
//!
//! The planes shown (#216): the scene and the `PresentX` UI plane are chosen and their parameters
//! validated by `planes.rs`, then handed to the presenter (`show_title` -> `present::compose`).
//!
//! Runs on `vkback-live`. Every 60 presents (or 5 s) it writes the telemetry window; that
//! present only formats cheap counters (`#232`): the texture-life and memory lines follow at the
//! next two presents (`Live::tele_deferred`), and the VRAM demotion planner advances one bounded
//! step per present (`VulkanBackend::step_vram_demotion`, obligation O24).
use super::*;

impl Live {
    pub(super) fn present(&mut self, resources: &[u64], plane_params: Option<&frame::present::PresentPlanes>) {
        // (#276) What this present shows is read by the display: not dead work.
        if self.be.prof_tags.unread.armed() {
            self.be.unread_named(resources);
            self.be.unread_named(&self.present_planes);
            self.be.unread_named(self.present_hint.as_slice());
        }
        self.be.res.pins.advance_frame();
        if self.be.dgc.is_some() {
            let cur_serial = self.be.sync.serial;
            let has_unsubmitted = !self.be.sync.ended.is_empty() || !self.be.sync.held.borrow().0.is_empty();
            let done = self.be.completed_serial();
            if let Some(dgc) = self.be.dgc.as_mut() {
                dgc.advance_frame(cur_serial, has_unsubmitted, done);
            }
        }
        if let Some(sh) = &self.be.srvshadow {
            sh.begin_present();
        }
        let demoted = crate::demote::take_demoted();
        if !demoted.is_empty() {
            self.be.refresh_demoted_texwatch(&demoted);
        }
        let arm = self.frec.at_present(self.stats.presents, self.busy_us, self.be.prof_snap());
        self.store_poll();
        let mark_rdc = self.mark();
        let now = std::time::Instant::now();
        if matches!(self.stats.presents, 1..=3) {
            let gap = now.duration_since(self.frame_started).as_secs_f64() * 1e3;
            (self.log)(&format!("vkback live: present {} after {gap:.0} ms; profile: {}", self.stats.presents, self.be.prof_report()));
            self.frec.prof_cleared();
        }
        let dt_ms = now.duration_since(self.frame_started).as_secs_f64() * 1e3;
        self.frame_ms.push(dt_ms);
        self.frame_started = now;
        let stream_backlog = (self.be.res.texw.dirty.len() + self.be.res.texw.refused_now()) as u32;
        self.governor.at_present(
            dt_ms as f32,
            self.busy_us,
            stream_backlog,
            now,
            || {
                self.be.tm.as_ref().map_or((0, 0), |t| {
                    let b = t.m.budget(umem::Kind::Vram);
                    (b.heap_usage, b.heap_budget)
                })
            },
            &mut *self.log,
        );
        match std::mem::take(&mut self.tele_deferred) {
            2 => {
                (self.log)(&self.be.life_report());
                self.tele_deferred = 1;
            }
            1 => (self.log)(&format!("  memory: {}; {}; {}", self.be.mem_report(), self.be.hold_report(), self.be.store_report())),
            _ => {}
        }
        let mut demote_tick = false;
        if self.frame_ms.len() >= 60 || (now.duration_since(self.last_log).as_secs() >= 5 && !self.frame_ms.is_empty()) {
            self.last_log = now;
            let tele_t0 = crate::tick::Tick::now();
            let mut v = std::mem::take(&mut self.frame_ms);
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            let s = &self.stats;
            let line = format!(
                "vkback live: {:.1} fps, {:.1} ms/frame median ({:.1} ms/frame recording and submitting lists) | lists run {} dropped {} | presents {} shown {} | lag {} MB | pipelines built {} | textures {} empty {} refreshed {} ({} MB) | targets unresolved {} | issues {} | slots retried after a refusal {} | {}",
                1000.0 / med.max(0.001),
                med,
                self.gpu_ms / v.len() as f64,
                s.lists_run,
                s.dropped_lists,
                s.presents,
                s.shown,
                self.lag >> 20,
                self.be.pipelines_built(),
                s.textures_uploaded,
                s.textures_empty,
                self.be.res.refreshed.0,
                self.be.res.refreshed.1 >> 20,
                s.targets_unresolved,
                self.be.issues.len(),
                s.slots_retried, self.be.desc.remade.report()
            );
            (self.log)(&line);
            // INVARIANT (#313): optimal-layout A/B counters, only when the toggle is on: how many
            // images were created optimal, how many are still optimal now (never bound as UAV),
            // how many demoted one-way on their first real UAV bind/clear (mode 2), and the
            // stateless mode 3 UAV barrier transitions since the last line (`optlayout`).
            let opt_mode = crate::optlayout::mode();
            if opt_mode > 0 {
                let (uav_enter, uav_exit) = crate::optlayout::take_uav_transitions();
                (self.log)(&format!(
                    "  opt_layout (mode={opt_mode}): eligible={} active_now={} demoted_on_uav={} uav_enter={} uav_exit={}",
                    self.be.res.opt_layout_eligible,
                    self.be.res.opt_layout_images.len(),
                    self.be.res.opt_layout_demoted_uav,
                    uav_enter,
                    uav_exit
                ));
            }
            if let Some(l) = self.be.queue_idle.take_line(v.len()) {
                (self.log)(&format!("  {l}"));
            }
            (self.log)(&format!("  profile since the last line: {}", self.be.prof_report()));
            self.frec.prof_cleared();
            for line in crate::lat::thread_lines() {
                (self.log)(&line);
            }
            (self.log)(&format!("  events since the last line: slot-read {} list-call {} view-table {} other-call {}; replayed slot reads {} (slot cache hits {}, misses not a view {} of them {} index slots) list calls {}", self.ev_counts[0], self.ev_counts[1], self.ev_counts[2], self.ev_counts[3], self.ev_counts[4], self.ev_counts[6], self.ev_counts[7], self.ev_counts[8], self.ev_counts[5]));
            self.ev_counts = [0; 9];
            if let Some(t) = self.be.tm.as_ref() {
                let u = t.m.stats();
                (self.log)(&format!("  umem so far: {} mappings entered, {} runs of earlier mappings rewritten (span_of upkeep), {} sparse bind flushes ({} binds queued, {} sent after merging; {} views in CPU-only spaces left unbound, {} in the pool window left unbound); lookups answered 'not mapped' for a mapping caught in a change {}; unviews left bound (UMEM_LAZY_UNBIND) {}, replaced by a bind {}, unbound later {}; stray-write detector checks {} (failed {}), changed while shown elsewhere {}, changed while shown nowhere {}", u.maps_entered, u.run_updates, u.bind_flushes, u.binds_queued, u.binds_sent, u.cpu_only_maps, u.host_maps, u.lookup_busy, u.unbinds_left, u.unbinds_saved, u.unbinds_late, u.stale_checks, u.stale_checks_failed, u.stale_changed_viewed, u.stale_strays));
            }
            (self.log)(&format!("  {}", crate::maporder::report()));
            if self.dedupe_check[0] > 0 {
                (self.log)(&format!("  dedupe check so far: {} reads left out by the PE side, {} would have changed the slot, {} would have touched a depth twin", self.dedupe_check[0], self.dedupe_check[1], self.dedupe_check[2]));
            }
            {
                let ss = &self.be.sync.sync_stats;
                (self.log)(&format!("  sync so far: {} ops, {} epochs ({} by descriptor conflicts, {} prologues skipped), {} barriers ({} title, {} attachment), {} indirect clamps in {} prologues ({} clamp dispatches, {} checked in line), {} submits; {}", ss.ops, ss.epochs, ss.conflict_epochs, ss.skipped_prologues, ss.barriers, ss.title_barriers, ss.attachment_barriers, ss.clamps, ss.clamp_prologues, ss.clamp_dispatches, ss.clamp_verifies, self.be.submits, self.be.vk.report()));
            }
            (self.log)(&format!(
                "  view table: entries {} shapes {}; events applied {} unparsed {}; textures filled by the GPU {}; submissions held behind waits {}, waits passed unmet at a present {}, wait values unreadable {}, small reads from umem's backing (GPU-only views) {}",
                self.table.entries.len(),
                self.table.shapes.len(),
                self.table_events[0],
                self.table_events[1],
                self.be.res.gpu_filled,
                self.wait_stats.0,
                self.wait_stats.1,
                self.value_unreadable.get(),
                crate::selfread::backing_reads()
            ));
            {
                let [lin, sw, xor, other, xor_mem] = self.be.res.tex_tiling;
                let w = &self.be.res.texw;
                (self.log)(&format!("  textures watched {} (writes reported {}, textures marked {}, through another view {}); tiling: linear {lin} (in place {}) swizzled {sw} xor {xor} (from title memory {xor_mem}) other {other}; CPU detile errors {}; GPU fills with byte runs {} ({} runs); pipelines queued {} draws dropped being made {}; placed textures superseded {} filled again from lower levels {}; placed views at 0 {} (target answered {}, targets at 0 {}); images from a level above 0 {} replaced {}; views with a min LOD clamp {}; let go idle {} refused (VRAM budget) {}; refills refused {} (put off though written again {}, filled later {}, waiting now {})", w.len(), w.reports.0, w.reports.1, w.reports.2, self.be.res.tex_in_place, frame::texture::detile_errors(), self.be.res.byte_run_fills.0, self.be.res.byte_run_fills.1, self.be.pipes.pipe_stats.0, self.be.pipes.pipe_stats.1, self.be.res.placed_gone, self.be.res.held_refills, self.be.res.at_zero.0, self.be.res.at_zero.1, self.be.res.at_zero.2, self.be.res.base_images, self.be.res.base_replaced, self.be.res.min_lod_views, self.be.res.let_go.0, self.be.res.let_go.1, w.put_off.0, w.put_off.1, w.put_off.2, w.refused_now()));
            }
            if let Some(line) = self.be.srvshadow.as_ref().map(|s| s.telemetry_line()) {
                (self.log)(&line);
            }
            (self.log)(&format!("  shaders so far: cache entries unusable and made again {}; {}", crate::shader::cache_remade_report(), crate::xlate::report()));
            (self.log)(&format!("  {}", self.be.cfg.tools.report()));
            for l in self.be.footprint_lines() {
                (self.log)(&l);
            }
            // INVARIANT (#232): the texture-life and memory lines (2-3 ms each to build) are written
            // at the next two presents, so the window's present carries neither.
            self.tele_deferred = 2;
            demote_tick = true;
            (self.log)(&format!("  pipeline state since the last line: {}", self.be.pipes.pstate.report()));
            // #214: the VRS counters (cumulative): proof the title uses RSSetShadingRate / the image and that the
            // device records vkCmdSetFragmentShadingRateKHR; absent on a device without the extension.
            if self.be.d.vrs.any() {
                (self.log)(&format!("  {}", crate::dev::vrs::report(&self.be.d.vrs, crate::config_overlay::vrs_mode())));
            }
            if let Some(line) = self.be.rtas.telemetry_summary() {
                (self.log)(&format!("  {line}"));
            }
            if let Some(dgc) = self.be.dgc.as_ref() {
                (self.log)(&format!("  {}", dgc.stats.take_line()));
            }
            if let Some(line) = self.governor.take_window_line() {
                (self.log)(&format!("  {line}"));
            }
            self.be.flush_hot_notes();
            for l in crate::notes::window_lines(&mut self.be.issues) {
                (self.log)(&l);
            }
            if let Some(line) = crate::uavclear::window_summary() {
                (self.log)(&format!("  {line}"));
            }
            for l in umem::loud::summary().into_iter().chain(umem::timeline::summary()) {
                (self.log)(&l);
            }
            self.gpu_ms = 0.0;
            self.be.pf("present: 60-present telemetry window lines", tele_t0);
        }
        // INVARIANT (#232): the VRAM demotion scan advances one bounded step per present (and its
        // heavy part runs on a helper thread); it may only start at the telemetry window.
        let td = crate::tick::Tick::now();
        self.be.step_vram_demotion(demote_tick, &mut *self.log);
        if let Some(sh) = self.be.srvshadow.clone() {
            let done = self.be.sync.done_serial;
            if demote_tick || self.stats.presents.is_multiple_of(15) {
                if sh.reclaim_under_pressure(done) > 0 {
                    self.be.srv_shadow_retry_slots();
                }
            } else {
                sh.reap_retired_slabs(done);
            }
        }
        self.be.pf("present: VRAM demotion planner step", td);
        if let Some(base) = crate::envc!("VKB_LIVE_SHOT").ok().map(std::ffi::OsStr::new).map(std::path::PathBuf::from) {
            // RenderDoc (ENABLE_VULKAN_RENDERDOC_CAPTURE=1): while `<shot>.rdc` exists, one frame
            // (present to present) is captured to `<shot>-rdc*.rdc`. A number N in the file: N
            // frames in a row, each its own capture (frame-against-frame comparisons).
            let rdc = base.with_extension("rdc");
            if self.rdc_on {
                rdc_call(21, self.be.d.instance.handle());
                self.rdc_on = false;
                (self.log)("vkback live: RenderDoc frame captured");
                match crate::present::count_left(&rdc) {
                    Some(n) => {
                        let _ = std::fs::write(&rdc, n.to_string());
                        rdc_call(19, self.be.d.instance.handle());
                        self.rdc_on = true;
                    }
                    None => {
                        let _ = std::fs::remove_file(&rdc);
                    }
                }
            } else if let Some(n) = mark_rdc {
                // A mark (hotkey.rs) with the layer loaded: this frame, present to present.
                rdc_template(&format!("{}-mark{n}-rdc", base.display()));
                rdc_call(19, self.be.d.instance.handle());
                self.rdc_on = true;
            } else if rdc.exists() {
                if rdc_template(&format!("{}-rdc", base.display())) {
                    rdc_call(19, self.be.d.instance.handle());
                    self.rdc_on = true;
                } else {
                    let _ = std::fs::remove_file(&rdc);
                    (self.log)("vkback live: RenderDoc is not loaded (ENABLE_VULKAN_RENDERDOC_CAPTURE=1)");
                }
            }
            self.be.skip_file_at_present(&base, &mut |l| (self.log)(l));
            self.toggles.at_present(&base, self.stats.presents, &mut |l| (self.log)(l));
            // `<shot>.gpuprof`: GPU time of the next frame by op class and title pipeline (gpuprof.rs).
            let gp = base.with_extension("gpuprof");
            // `VKB_FREC_ARM` (frec.rs): every frame of a window, reports kept for the slow ones only.
            let windowed = std::mem::take(&mut self.frec_window);
            if std::mem::take(&mut self.gpuprof) {
                let lines = self.be.gpu_prof_report();
                if !windowed || arm.keep_report {
                    (self.log)(&format!("gpuprof: frame of present {} follows", self.stats.presents.saturating_sub(1)));
                    for line in lines {
                        (self.log)(&line);
                    }
                }
                let _ = std::fs::remove_file(&gp);
            } else if self.be.prof_tags.unread.phase == crate::gpuprof::unread::Phase::Ahead {
                // (#276) The frame after the profiled one is over: what nothing read.
                for line in self.be.gpu_unread_report() {
                    (self.log)(&line);
                }
            }
            // (#276) A `<shot>.gpuprof` request opens the census window one frame ahead: the lead
            // frame hashes BLAS inputs, and the profile starts at the next present.
            let lead = !arm.start && gp.exists() && self.be.prof_tags.unread.phase == crate::gpuprof::unread::Phase::Off;
            if lead {
                self.be.prof_tags.unread.begin();
            }
            if !lead && (arm.start || gp.exists()) {
                let mut mode = crate::gpuprof::ProfTags::env_mode();
                if gp.exists()
                    && std::fs::read_to_string(&gp).is_ok_and(|s| s.trim().eq_ignore_ascii_case("pass"))
                {
                    mode = crate::gpuprof::GpuProfMode::Pass;
                }
                self.be.gpu_prof_start_mode(mode);
                self.gpuprof = true;
                self.census_start();
                self.frec_window = arm.start;
            }
            // `<shot>.texcheck`: the texture contents against title memory now (`texcheck`).
            let tc = base.with_extension("texcheck");
            if tc.exists() {
                let dir = base.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
                for line in self.be.tex_check(&dir) {
                    (self.log)(&line);
                }
                let _ = std::fs::remove_file(&tc);
            }
            // `<shot>.dump`: raw contents of the images it names by description (`dump`).
            let dp = base.with_extension("dump");
            if let Ok(spec) = std::fs::read_to_string(&dp) {
                for line in self.be.dump_images(&base, &spec) {
                    (self.log)(&line);
                }
                let _ = std::fs::remove_file(&dp);
            }
            let flag = base.with_extension("trace");
            if let Some(mut t) = self.trace.take() {
                use std::io::Write;
                let _ = writeln!(t, "present: call {:x?} hint {:x?} -> {:?}", resources, self.present_hint, self.present_hint.or(resources.first().copied()).and_then(|r| self.be.image_info(r)));
                for line in self.be.target_census() {
                    let _ = writeln!(t, "census {line}");
                }
                self.be.debug_ops(false);
                let _ = std::fs::remove_file(&flag);
            } else if flag.exists() {
                self.trace = std::fs::File::create(base.with_extension("trace.txt")).ok();
                self.be.debug_ops(true);
                if let Some(t) = self.trace.as_mut() {
                    use std::io::Write;
                    let _ = writeln!(t, "present source {:x?}; issues {:?}", resources, self.be.issues);
                }
            }
        }
        // Per-op frames asked for through `<shot>.watch` or by the structure check (watch.rs, rtcheck.rs).
        if let Some(on) = crate::watch::frame_mode(self.trace.is_some()) {
            self.be.debug_ops(on);
        }
        // What the ExecuteIndirect clamp changed in the title's records since the last present (rule 32).
        self.be.present_no = self.stats.presents;
        for l in self.be.clamp_reports() {
            (self.log)(&l);
        }
        // Title memory reached by address past the title window, per shader (rule 32).
        if let Some(l) = self.be.past_report(self.stats.presents) {
            (self.log)(&l);
        }
        // `<shot>.probe`: one frame's pixel history (pixprobe.rs), in per-op mode.
        if let Some(base) = crate::envc!("VKB_LIVE_SHOT").ok().map(std::ffi::OsStr::new).map(std::path::PathBuf::from) {
            match self.be.probe_at_present(&base, &mut |l| (self.log)(l)) {
                Some(true) => self.be.debug_ops(true),
                Some(false) if self.trace.is_none() => self.be.debug_ops(false),
                _ => {}
            }
        }
        crate::rtcheck::present(self.stats.presents);
        self.be.trim();
        self.be.refresh_dirty();
        let t0 = crate::tick::Tick::now();
        self.be.flush_setup();
        self.be.pf("present: setup flush (incl. waiting for the submission thread)", t0);
        let t0 = crate::tick::Tick::now();
        let complete = self.be.pipelines_at_present(&mut *self.log);
        self.be.pf("present: pipelines (compile hold, collect, warm-up, sweep)", t0);
        let hinted = std::mem::take(&mut self.present_planes);
        // INVARIANT (#216): validated decoded PresentX plane parameters (72-byte stride, U28)
        // apply by default; a plane 1 resource that is not a known image falls back to the
        // pre-#216 UI choice without applying plane 1's parameters (`planes::descs`).
        let Some((src, over_id)) = planes::choose(resources, &hinted, self.present_hint, plane_params, true) else { return };
        let Some((img, w, h, fmt)) = self.be.image_of(src) else { return };
        let image = |id: u64| Some((id, self.be.image_of(id)?));
        let over = over_id.and_then(image).or_else(|| planes::choose(resources, &hinted, self.present_hint, plane_params, false).and_then(|(_, o)| o).and_then(image));
        // INVARIANT (#216): plane 1's parameters apply only to the image that plane names (`planes::descs`).
        let (plane_descs, refused) = planes::descs(plane_params, (w, h), over.map(|(id, (_, ow, oh, _))| (id, ow, oh)), true);
        let over = over.map(|(_, o)| o);
        if let Some(line) = self.plane_probe.note(plane_params, true, &refused) {
            (self.log)(&line);
        }
        if let Some((_, ow, oh, ofmt)) = over
            && !self.logged_two_plane
        {
            self.logged_two_plane = true;
            (self.log)(&format!("vkback live: compositing 2 planes in linear light (#216): scene {w}x{h} {fmt:?} + overlay {ow}x{oh} {ofmt:?}; plane parameters {:?}", plane_descs));
        }
        if self.lag > self.lag_limit || !complete {
            return;
        }
        let t0 = crate::tick::Tick::now();
        if self.be.show_title(img, w, h, fmt, over, plane_descs, &mut *self.log) {
            self.stats.shown += 1;
        }
        self.be.pf("present: window show (acquire, record the blit)", t0);
    }
}
