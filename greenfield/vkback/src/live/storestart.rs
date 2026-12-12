//! The shader store's start in the live renderer (vkback shaderstore.rs): the shader table is
//! `Live`'s, so the store's pipelines are entered here.
use super::Live;

impl Live {
    /// The shader store (`shaderstore`): opened for recording, and the start read queued on a
    /// translation thread (`shaderstore::read_start`: every translation's interface, the store's
    /// containers and recorded pipelines). The renderer reads no file: `store_poll` takes the
    /// result at a present.
    pub(super) fn store_start(&mut self) {
        self.be.sstore = crate::shaderstore::Store::open(crate::shaderstore::dir());
        // #275: the footprint sampler (opt-in, `BOXON_FOOTPRINT=<seconds>`; its own thread).
        self.be.sstore.foot = crate::footprint::start(&self.be.cfg.tools);
        if self.be.sstore.foot.is_some() {
            (self.log)("vkback live: footprint telemetry on (BOXON_FOOTPRINT): process RSS / PSS / private memory and Boxon's buckets, one `footprint:` line per sample");
        }
        let source = self.be.sstore.dir().map(crate::shaderstore::source_path);
        if source.is_none() {
            (self.log)("vkback live: shader store off (VKB_SHADER_STORE=0): nothing recorded, no warm-up; translations in this run's own database");
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.be.sstore.start = Some(rx);
        let tools = self.be.cfg.tools.clone();
        crate::xlate::queue(String::new(), true, Box::new(move || {
            let _ = tx.send(crate::shaderstore::read_start(&tools, source.as_deref()));
        }));
    }

    /// At a present: the start read's result once it is there. Its pipelines are queued for the
    /// warm-up, their shaders entered in the shader table (the title's own containers get the same
    /// indices, before or after).
    pub(super) fn store_poll(&mut self) {
        let Some(rx) = self.be.sstore.start.as_ref() else { return };
        let s = match rx.try_recv() {
            Ok(s) => s,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            // The job panicked (counted and said by the pool): no warm-up in this run.
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.be.sstore.start = None;
                (self.log)("vkback live: shader store: the start read did not finish (no warm-up; shaders are looked up one by one)");
                return;
            }
        };
        self.be.sstore.start = None;
        for e in &s.errors {
            (self.log)(&format!("vkback live: ERROR shader store: start read: {e}"));
        }
        let mut infos = Vec::with_capacity(s.pipes.len());
        for p in s.pipes {
            let shaders = p.shaders.iter().map(|(stage, hash, len)| (stage.clone(), self.objects.shader_known(stage, *hash, *len))).collect();
            infos.push(frame::objects::PipelineInfo { shaders, graphics: p.graphics, graphics_bad: false });
        }
        self.sync_shaders();
        let n = infos.len();
        let warm_known = self.be.warm_loaded(s.warm);
        (self.log)(&format!("vkback live: pipeline warm-up: {warm_known} pipelines known from earlier runs (the store's recorded pipelines)"));
        self.be.sstore.started(s.known);
        self.be.store_warm_queue(infos);
        (self.log)(&format!(
            "vkback live: shader store {}: {} pipelines recorded, {n} queued for the warm-up ({} without a container, {} without a readable state), {} containers, {} shaders known; shader db {}: {} translations' interfaces read; {} scratch folders of killed runs removed; read in {:.2} s on a translation thread",
            self.be.sstore.dir().map_or_else(|| "off".into(), |d| d.display().to_string()),
            s.recorded,
            s.no_container,
            s.no_state,
            s.containers,
            self.objects.shaders.len(),
            self.be.cfg.tools.db.display(),
            s.interfaces,
            s.swept,
            s.took.as_secs_f64()
        ));
    }

    /// The backend's view of the shader table: what was added since.
    pub(super) fn sync_shaders(&mut self) {
        while self.shaders_known < self.objects.shaders.len() {
            let s = &self.objects.shaders[self.shaders_known];
            self.be.cfg.shaders.push((s.stage.clone(), s.hash.iter().map(|b| format!("{b:02x}")).collect()));
            self.shaders_known += 1;
        }
    }
}
