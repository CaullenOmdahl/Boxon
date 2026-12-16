//! `VulkanBackend` construction, device/pipeline/root-buffer setup, command-buffer
//! synchronization, and pipeline-compilation helpers.
//!
//! Extracted from `lib.rs` so the crate root stays concise while keeping all `VulkanBackend`
//! initialization, setup recording, descriptor-queueing, and pipeline-building internals together.

use crate::*;

impl VulkanBackend {
    pub fn new(cfg: Config) -> Result<VulkanBackend, String> {
        crate::tick::calibrate();
        Self::with_dev(cfg, Dev::new()?, None)
    }

    pub fn with_dev(cfg: Config, d: Dev, tm: Option<tmem::TitleMemory>) -> Result<VulkanBackend, String> {
        // VKB_VALDUMP: the intermediate-value buffer, before any pipeline is made (spv_pass/valdump.rs).
        spv_pass::valdump::init(&d);
        let host_path = cfg.capture.join("host.bin");
        // Live (no capture): no host.bin, the index is empty.
        let host = if host_path.exists() { hostbin::index(&host_path).map_err(|e| format!("host.bin: {e}"))? } else { HostIndex { packed: false, textures: vec![] } };
        let n = cfg.heap_slots;
        let e = |x: vk::Result| format!("vulkan: {x}");
        unsafe {
            let layout = layout::make(&d, n)?;
            let [l0, _] = layout.sets;
            let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
            let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            d.instance.get_physical_device_properties2(d.phys, &mut p2);
            let dsz = [
                props.sampled_image_descriptor_size as u64,
                props.storage_image_descriptor_size as u64,
                props.uniform_texel_buffer_descriptor_size as u64,
                props.storage_texel_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.uniform_buffer_descriptor_size as u64,
            ];
            let sampler_size = props.sampler_descriptor_size as u64;
            let boff: Vec<u64> = (0..7).map(|i| dbx.get_descriptor_set_layout_binding_offset(l0, i)).collect();
            let size0 = dbx.get_descriptor_set_layout_size(l0);
            let dbuf0 = d.buffer(size0, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST, false)?;
            let dbuf1 = d.buffer(2048 * sampler_size, vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST, false)?;
            desccheck::set_bases(dbuf0.addr, dbuf1.addr);
            let stage = d.buffer(STAGE_SIZE, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            // #275: the footprint line names the staging buffer's configured size (not what is resident).
            crate::footprint::STAGING_BYTES.store(STAGE_SIZE, std::sync::atomic::Ordering::Relaxed);
            let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let timeline = d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None).map_err(e)?;
            let mut ctl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let compute_timeline = d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ctl), None).map_err(e)?;
            // umem's sparse unbinds wait for these timelines at the last value submitted (`dev::submit_on`).
            if let Some(m) = &d.keep {
                m.set_reader_timeline(timeline);
                m.set_async_reader_timeline(d.async_timeline);
                m.set_compute_reader_timeline(compute_timeline);
                m.reader_reserve(1); // work recorded before the first submission signals 1 (`bump_serial`)
            }
            let (set_layouts, pipe_layout) = (layout.sets, layout.pipe);
            let samplers: Vec<vk::Sampler> = vec![];
            let mesh = ash::ext::mesh_shader::Device::new(&d.instance, &d.dev);
            let vk = tape::Tape::new(
                tape::Fns { dev: d.dev.clone(), m5: d.m5.clone(), mesh, dbx: dbx.clone(), debug_utils: d.debug_utils.clone(), fsr: d.fsr.clone(), dgc: d.dgc.clone() },
                d.pool,
                d.family,
                d.title_compute_tape_target(),
            );
            // INVARIANT (#468): Initialize opt-in DGC state and publish `PIPE_DGC` before any
            // graphics pipeline is built. Default-off (`VKB_DGC != "1"`) keeps `PIPE_DGC = false`.
            let dgc_state = if dgc::enabled() && d.dgc.is_some() {
                match dgc::DgcState::init(&d, pipe_layout) {
                    Ok(st) => {
                        pipejob::PIPE_DGC.store(true, std::sync::atomic::Ordering::Relaxed);
                        eprintln!(
                            "vkback: dgc: enabled (VKB_DGC=1, min_run={}, max_seq={}, dyn_pl={})",
                            st.min_run, st.dev.caps.max_indirect_sequence_count, st.dev.caps.dynamic_pipeline_layout
                        );
                        Some(st)
                    }
                    Err(e) => {
                        pipejob::PIPE_DGC.store(false, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("vkback: dgc: init failed (falling back to normal draws): {e}");
                        None
                    }
                }
            } else {
                pipejob::PIPE_DGC.store(false, std::sync::atomic::Ordering::Relaxed);
                None
            };
            crate::config_overlay::set_vrs_supported(d.vrs.supported());
            let gpl_on = gpl::enabled(d.gpl_fast);
            let accel_fn = rtas::RtasPool::is_supported(&d).then(|| ash::khr::acceleration_structure::Device::new(&d.instance, &d.dev));
            // #312/#362: default-on stable-SRV ReBAR shadow cache on discrete GPUs (`VKB_SRV_SHADOW=0`
            // disables); default-off on UMA / integrated APUs where GTT and VRAM share physical DRAM.
            // INVARIANT (#362): pass `tm.m.is_uma()` so UMA skips redundant DRAM->DRAM mirroring.
            let srvshadow = if let Some(t) = tm.as_ref() {
                srvshadow::SrvShadowCache::from_env_for(
                    srvshadow::VkAllocator::new(&d).map(|a| Box::new(a) as Box<dyn srvshadow::SlabAllocator>),
                    n.max(RAW_TWIN) as usize,
                    t.m.is_uma(),
                )
            } else {
                None
            };
            let mut rtas = rtas::RtasPool::new(if accel_fn.is_some() { rtas::RtasPool::query_min_scratch_alignment(&d.instance, d.phys) } else { 256 });
            if accel_fn.is_some() { rtas.set_desc_layout(dbx.get_descriptor_set_layout_binding_offset(l0, layout::AS_BINDING), props.acceleration_structure_descriptor_size as u64, n.max(RAW_TWIN)); }
            let memory_priority = d.memory_priority;
            let mut be = VulkanBackend {
                rec: listrec::ListRec::new(),
                status: vec![],
                list_start: (0, 0, 0, BTreeMap::new()),
                d,
                cfg,
                host,
                host_path,
                timeline,
                compute_timeline,
                tm,
                desc: state::DescriptorState {
                    set_layouts,
                    pipe_layout,
                    dbx,
                    dsz,
                    null_blobs: [Blob::new(0); 7],
                    sampler_size,
                    boff,
                    dbuf0,
                    dbuf1,
                    stage,
                    stage_head: 0,
                    pending: vec![],
                    samplers,
                    heap_samplers: vec![],
                    sampler_cache: HashMap::new(),
                    sampler_epoch: 0,
                    view_cache: viewcache::ViewBlobCache::new(),
                    tex_epoch: 0,
                    img_blobs: HashMap::new(),
                    slot_view: HashMap::new(),
                    aside: Default::default(),
                    heaps: HashMap::new(),
                    view_heaps: Vec::new(),
                    unmapped_view_heaps: Vec::new(),
                    view_addr: Default::default(),
                    mem_base: RAW_TWIN - flatviews::SLOTS - 1,
                    buffer_views: vec![],
                    zero_buf: None,
                    strides: None,
                    stride_owed: None,
                    buffer_slots: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                    read_hooks: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                    image_slots: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                    uav_image_slots: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                    non_null_slots: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                    twins: HashMap::new(),
                    twin_slots: HashMap::new(),
                    twin_buf: None,
                    twin_copies: 0,
                    exact: exact::Homes::default(),
                    exact_buf: None,
                    exact_back: Vec::new(),
                    exact_backs: 0,
                    exact_copies: 0,
                    index_slots: false,
                    paced_placed: HashMap::default(),
                    uncache: vec![],
                    retry_slots: vec![],
                    slot_retry: Default::default(),
                    superseded: vec![],
                    remade: Default::default(),
                    refused_slots: HashSet::new(),
                    slot_dbg: HashMap::new(),
                },
                srvshadow,
                res: state::ResidencyState {
                    images: HashMap::new(),
                    retired: vec![],
                    arena: arena::Arena::with_memory_priority(memory_priority),
                    arena_of: HashMap::new(),
                    img_pool: imgpool::ImgPool::with_max_bytes(imgpool::ImgPool::max_bytes_for_vram(
                        arena::detected_vram_bytes(),
                    )),
                    views: HashMap::new(),
                    views_of: HashMap::new(),
                    attach_cache: HashMap::new(),
                    attach_of: HashMap::new(),
                    opt_layout_images: HashSet::new(),
                    opt_layout_views: HashSet::new(),
                    opt_images: HashMap::new(),
                    opt_layout_eligible: 0,
                    opt_layout_demoted_uav: 0,
                    nulls: HashMap::new(),
                    target_bytes: Default::default(),
                    buffers: HashMap::new(),
                    pins: crate::pins::DirectBufferPins::default(),
                    gone_ids: HashSet::new(),
                    placed_ids: HashMap::new(),
                    placed_next: 0,
                    placed_at: BTreeMap::new(),
                    placed_keys: HashMap::new(),
                    held_from: HashMap::new(),
                    targets_at: BTreeMap::new(),
                    target_ids: HashMap::new(),
                    target_va: HashMap::new(),
                    target_last_used: HashMap::new(),
                    pressure_win: std::cell::Cell::new(crate::residency::PressureWindowStats::default()),
                    shown: Default::default(),
                    kept_shown: HashMap::new(),
                    slot_img: Vec::new(),
                    img_slots: HashMap::new(),
                    lazy: HashMap::new(),
                    naming: HashMap::new(),
                    unnamed: HashMap::new(),
                    frame_no: 0,
                    room_at: (std::time::Instant::now(), true),
                    let_go: (0, 0),
                    placed_gone: 0,
                    held_refills: 0,
                    base_images: 0,
                    base_replaced: 0,
                    at_zero: (0, 0, 0),
                    min_lod_views: 0,
                    tex: None,
                    fill_ring: None,
                    fill_zeros: None,
                    life: Default::default(),
                    run_ring: None,
                    upload_ring: None,
                    cpu_uploads: (0, 0),
                    host_image_copies: (0, 0),
                    runs: Default::default(),
                    gpu_filled: 0,
                    byte_run_fills: (0, 0),
                    tex_keys: BTreeMap::new(),
                    fill_info: HashMap::new(),
                    refreshed: (0, 0),
                    texw: Default::default(),
                    tex_tiling: [0; 5],
                    tex_in_place: 0,
                    fill_clock: Default::default(),
                },
                sync: state::SyncState {
                    dirty: true,
                    serial: 0,
                    last_draw_serial: 0,
                    last_shader_ops: (0, 0, 0),
                    done_serial: 0,
                    compute_serial: 0,
                    compute_done_serial: 0,
                    compute_recording: false,
                    compute_inflight: vec![],
                    last_setup_gfx_serial: 0,
                    compute_synced_setup_gfx: 0,
                    comp_wait_pending: std::cell::Cell::new(0),
                    compute_sync_carry: crate::state::SavedSyncCarry::default(),
                    async_serial: 0,
                    async_wait_pending: std::cell::Cell::new(0),
                    async_inflight: vec![],
                    inflight: vec![],
                    pool_trimmed: std::time::Instant::now(),
                    cb: None,
                    ended: vec![],
                    cb_gen: 0,
                    held: Default::default(),
                    held_failed: Default::default(),
                    submitter: None,
                    setup: None,
                    setup_ops: 0,
                    setup_gen: 0,
                    setup_kind: "",
                    setup_temps: vec![],
                    setup_fills: vec![],
                    setup_bytes: 0,
                    inflight_temps: vec![],
                    batch: crate::envc!("VKB_SYNC_OPS").is_err(),
                    precise: crate::envc!("VKB_SYNC_OPS").is_err() && crate::envc!("VKB_SYNC").map_or(true, |v| v != "global"),
                    direct: false,
                    need_barrier: false,
                    war_barrier: None,
                    after_barrier: false,
                    att_written: HashSet::new(),
                    clear_att: None,
                    epoch_reads: Default::default(),
                    cur_reads: Default::default(),
                    conflict: false,
                    epoch_copies: vec![],
                    epoch_clamps: vec![],
                    clamp_pro: None,
                    clamp_pro_gen: 0,
                    pro_root_uavs: Vec::new(),
                    since: (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                    body_ops: 0,
                    pass_open: None,
                    stage1_preparing: false,
                    opt_demote_deferred: false,
                    bound: (vk::CommandBuffer::null(), [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]),
                    desc_bound: [false; 2],
                    last_quad: None,
                    sync_stats: SyncStats::default(),
                },
                pipes: state::PipelineState {
                    pipelines: HashMap::new(),
                    built: HashMap::new(),
                    layouts: HashMap::new(),
                    building: 0,
                    pcache: vk::PipelineCache::null(),
                    pcache_path: None,
                    pcache_off: None,
                    pcache_saved: (std::time::Instant::now(), 0),
                    workers: None,
                    gpl: gpl_on.then(|| std::sync::Arc::new(gpl::GplCache::default())),
                    making: HashMap::new(),
                    making_n: 0,
                    pipe_failed: HashMap::new(),
                    rect_refused: Default::default(),
                    hold: pipewait::Hold::new(),
                    translating: Default::default(),
                    pipe_stats: (0, 0),
                    builders: HashSet::default(),
                    skip_pipes: crate::envc!("VKB_SKIP_FILE").ok().and_then(|f| std::fs::read_to_string(f).ok()).map(|t| skiplist::parse(&t)).unwrap_or_default(),
                    prev_pipe: 0,
                    warm: None,
                    warm_started: HashSet::new(),
                    warm_infos: HashMap::new(),
                    warm_inserted: HashSet::new(),
                    signatures: HashMap::new(),
                    scratch: None,
                    scratch_next: 0,
                    clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                    clamp_rep: None,
                    clamp_tags: clampreport::Tags::default(),
                    flat_past: None,
                    flat_bda: None,
                    flat_bda_null: None,
                    flat_past_seen: 0,
                    flat_past_counts: Vec::new(),
                    detile: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                    rect: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                    rect_buf: None,
                    rect_next: 0,
                    writeback: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                    pstate: Default::default(),
                    last_vb_slots: vec![],
                    last_vb_floats: 0,
                    threads_x: 0,
                },
                vk,
                present_no: 0,
                touched: vec![],
                issues: BTreeMap::new(),
                dispatches: 0,
                indirects: 0,
                lost: false,
                submits: 0,
                qpool: vk::QueryPool::null(),
                qstats: crate::envc!("VKB_STATS").is_ok_and(|v| v != "0" && !v.is_empty()),
                snap: None,
                written: Default::default(),
                texback: Default::default(),
                slot_writes: (0, 0),
                msdebug: None,
                mem_watch: HashMap::new(),
                // VKB_WATCH_PIPELINE=<hex id>: dumps the push words of that pipeline's draws and
                // dispatches, and notes slot views for the dump. Owner: vkback (greenfield/main).
                // Reason: debugging one pass's bindings. Remove once the world renders as on the
                // D3D12 path and per-draw diffs (rule 8) replace hand dumps.
                watch: crate::envc!("VKB_WATCH_PIPELINE").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
                watch_saved: 0,
                probe: None,
                cur_seq: 0,
                draws: 0,
                gpu_clock: 0,
                stamps: Vec::new(),
                live: false,
                sstore: Default::default(),
                prof: Default::default(),
                hot_counts: Default::default(),
                prof_open: Default::default(),
                ts_pool: vk::QueryPool::null(),
                ts_n: 0,
                mk_pool: vk::QueryPool::null(),
                marks: vec![],
                lat_pool: vk::QueryPool::null(),
                lat_next: Default::default(),
                lat_pending: Default::default(),
                queue_idle: Default::default(),
                marks_on: crate::envc!("VKB_MARKS").map_or(true, |v| v != "0"),
                mark_tags: vec![],
                prof_tags: gpuprof::ProfTags::default(),
                prof_indirect: vec![],
                object_names: HashMap::default(),
                rtas,
                accel_fn,
                dgc: dgc_state,
            };
            be.mk_pool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MK_CAP), None).map_err(|e| format!("timestamp pool: {e}"))?;
            let mp = be.mk_pool;
            be.d.one_shot(|cb| be.d.dev.cmd_reset_query_pool(cb, mp, 0, MK_CAP))?;
            be.ts_pool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(TS_CAP), None).map_err(|e| format!("timestamp pool: {e}"))?;
            let tp = be.ts_pool;
            be.d.one_shot(|cb| be.d.dev.cmd_reset_query_pool(cb, tp, 0, TS_CAP))?;
            if be.qstats {
                let flags = vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS | vk::QueryPipelineStatisticFlags::TASK_SHADER_INVOCATIONS_EXT | vk::QueryPipelineStatisticFlags::MESH_SHADER_INVOCATIONS_EXT;
                be.qpool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).query_count(1).pipeline_statistics(flags), None).map_err(|e| format!("query pool: {e}"))?;
            }
            be.pipes.pcache_path = if crate::envc!("VKB_NO_PIPELINE_CACHE").ok().map(std::ffi::OsStr::new).is_some() { None } else { pipejob::cache_path(&be.d.instance.get_physical_device_properties(be.d.phys)) };
            be.pipes.pcache_off = pipejob::cache_skip_reason(std::env::var("MESA_VK_TRACE").ok().as_deref(), std::env::var("ENABLE_VULKAN_RENDERDOC_CAPTURE").ok().as_deref());
            let (cache, how) = pipejob::load_cache(&be.d.dev, be.pipes.pcache_path.as_ref(), be.pipes.pcache_off);
            be.pipes.pcache = cache;
            match how {
                pipejob::CacheLoad::Empty => {}
                pipejob::CacheLoad::Loaded(n) => eprintln!("vkback: pipeline cache loaded: {:.1} MB", n as f64 / 1048576.0),
                pipejob::CacheLoad::TooBig(n) => {
                    let ex = format!("{:.1} MB > {} MB: {:?}", n as f64 / 1048576.0, pipejob::MAX_CACHE_BYTES >> 20, be.pipes.pcache_path);
                    eprintln!("vkback: pipeline cache not loaded (over the size limit): {ex}");
                    be.note("pipeline cache not loaded (over the size limit)", || ex);
                }
                pipejob::CacheLoad::Skipped(r) => {
                    eprintln!("vkback: pipeline cache neither loaded nor saved: {r}");
                    be.note("pipeline cache neither loaded nor saved (capture tool)", || r.to_owned());
                }
            }
            be.setup_root_buffers()?;
            Ok(be)
        }
    }

    /// t255, the zeroed buffer, and the views over title memory (`flatviews.rs`).
    fn setup_root_buffers(&mut self) -> Result<(), String> {
        self.null_fill()?;
        let dz = self.d.buffer(16 << 20, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, dz.buf, 0, vk::WHOLE_SIZE, 0) })?;
        self.desc.zero_buf = Some(dz);
        // Device-local: entries are written in command order through the staging copies (a CPU write would race recorded ops).
        let st = self.d.buffer(SLOT_STRIDES_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, st.buf, 0, vk::WHOLE_SIZE, 0) })?;
        let scratch = self.d.buffer_bar(SCRATCH_SLOTS * 64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER).or_else(|_| self.d.buffer(SCRATCH_SLOTS * 64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER, true))?;
        self.pipes.scratch = Some(scratch);
        unsafe {
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/clamp.spv")).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            // Report buffer address (0..=1) and VkPhysicalDeviceLimits::maxComputeWorkGroupCount (2..=4).
            let rep = self.d.buffer_readback(clampreport::BYTES, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            std::ptr::write_bytes(rep.ptr, 0, clampreport::BYTES as usize);
            let wg = self.d.limits.max_compute_work_group_count;
            let words = [rep.addr as u32, (rep.addr >> 32) as u32, wg[0], wg[1], wg[2]];
            let entries: [vk::SpecializationMapEntry; 5] = std::array::from_fn(|i| {
                vk::SpecializationMapEntry::default().constant_id(i as u32).offset((i * 4) as u32).size(4)
            });
            let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            self.pipes.clamp_rep = Some(rep);
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&spec)).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.pipes.clamp = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/rect.spv")).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.pipes.rect = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/writeback.spv")).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.pipes.writeback = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv")).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl2 = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl2);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.pipes.detile = (p, pl2);
            self.res.runs.rows_pipe = self.make_detile_rows(pl2)?;
            self.res.runs.rows_multi_pipe = self.make_detile_rows_multi(pl2)?;
        }
        self.pipes.rect_buf = Some(self.d.buffer(RECT_SLOTS * RECT_SLOT, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER, false)?);
        self.desc.strides = Some(st);
        self.write_flat_views();
        Ok(())
    }

    /// `binding`: 2 UTB, 3 STB, 4/5 SSBO, 6 UBO. `addr` 0 gives the null descriptor.
    pub(crate) fn buf_blob(&self, binding: u32, addr: u64, range: u64, format: vk::Format) -> Blob {
        descjob::buf_blob(&self.desc.dbx, &self.desc.dsz, binding, addr, range, format)
    }

    pub(crate) fn sampler_blob(&self, s: vk::Sampler) -> Blob {
        let mut out = Blob::new(self.desc.sampler_size);
        let g = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &s });
        unsafe { self.desc.dbx.get_descriptor(&g, &mut out) };
        out
    }

    fn desc_off(&self, binding: u32, index: u32) -> u64 {
        self.desc.boff[binding as usize] + u64::from(index) * self.desc.dsz[binding as usize]
    }

    /// Queues a write the GPU performs in command order (copied from staging before the next op).
    pub(crate) fn queue_write(&mut self, buf: vk::Buffer, off: u64, bytes: &[u8]) {
        if self.sync.direct {
            // An Execute's slots made aside: behind the helper's jobs, in order (`descjob`).
            if self.collecting()
                && let Some(sel) = self.sel_of(buf) {
                    for (i, chunk) in bytes.chunks(descjob::JOB_BYTES_MAX).enumerate() {
                        let mut data = [0u8; descjob::JOB_BYTES_MAX];
                        data[..chunk.len()].copy_from_slice(chunk);
                        self.desc_job(descjob::Job::Bytes { sel, len: chunk.len() as u8, off: off + (i * descjob::JOB_BYTES_MAX) as u64, data });
                    }
                    return;
                }
            // (As `run_job`'s check, for the bytes written without a job: image and sampler
            // descriptors, audit A0.)
            if self.aside_in_flight() {
                let (index_slots, in_list) = (self.desc.index_slots, self.sync.cb.is_some());
                self.note("descriptor bytes written on the renderer while a helper batch is in flight (order lost)", || format!("+{off:#x} len {}; index slots {index_slots}, in a list {in_list}", bytes.len()));
            }
            let ptr = if buf == self.desc.dbuf0.buf {
                self.desc.dbuf0.ptr
            } else if buf == self.desc.dbuf1.buf {
                self.desc.dbuf1.ptr
            } else {
                self.desc.strides.as_ref().filter(|b| b.buf == buf).map_or(std::ptr::null_mut(), |b| b.ptr)
            };
            if !ptr.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(off as usize), bytes.len()) };
                return;
            }
        }
        let mut data = [0u8; DESC_MAX];
        data[..bytes.len()].copy_from_slice(bytes);
        self.desc.pending.push(PendingWrite { buf, off, data, len: bytes.len() as u8 });
    }

    pub(crate) fn queue_desc(&mut self, binding: u32, index: u32, blob: &[u8]) {
        // Past the binding's slots the bytes would land in the next binding or past the buffer:
        // not written, counted (desccheck.rs).
        if !desccheck::check_slot(binding, index, desc_counts(self.cfg.heap_slots)[binding as usize]) {
            return;
        }
        self.desc.non_null_slots.insert(if index >= RAW_TWIN { index - RAW_TWIN } else { index });
        let (buf, off) = (self.desc.dbuf0.buf, self.desc_off(binding, index));
        self.queue_write(buf, off, blob);
    }

    /// Writes a resource descriptor into `dbuf0` via GPU-ordered staging copy on the setup stream
    /// (`PendingWrite` -> `pre_op_inner`) instead of direct CPU memory writes.
    ///
    /// // INVARIANT (#197, #201): Used by `hold_new_keep_prev` when binding a fresh stateful target/UAV
    /// // (`mem_ready <= done_serial`) so in-flight batch `B_prev` finishes before the `dbuf0` copy
    /// // without stalling `vkback-live` on `vkWaitSemaphores` (`wait_fresh`).
    pub(crate) fn queue_desc_gpu_ordered(&mut self, binding: u32, index: u32, blob: &[u8]) {
        if !desccheck::check_slot(binding, index, desc_counts(self.cfg.heap_slots)[binding as usize]) {
            return;
        }
        self.desc.non_null_slots.insert(if index >= RAW_TWIN { index - RAW_TWIN } else { index });
        let (buf, off) = (self.desc.dbuf0.buf, self.desc_off(binding, index));
        let mut data = [0u8; DESC_MAX];
        data[..blob.len()].copy_from_slice(blob);
        self.desc.pending.push(PendingWrite { buf, off, data, len: blob.len() as u8 });
        let cb = match self.sync.setup {
            Some(cb) => cb,
            None => match self.vk.alloc_real() {
                Ok(cb) => {
                    self.sync.setup = Some(cb);
                    self.sync.setup_ops = 0;
                    self.setup_span_open(cb, crate::gpuprof::SETUP_OTHER);
                    cb
                }
                Err(_) => return,
            },
        };
        self.setup_span(cb, crate::gpuprof::SETUP_OTHER);
        self.pre_op_inner(cb);
        self.sync.setup_ops += 1;
    }

    /// Fills a whole descriptor array with one blob (initial state), through staging, immediately.
    fn fill_array(&mut self, binding: u32, count: u32, blob: &[u8]) -> Result<(), String> {
        let sz = blob.len() as u64;
        let total = u64::from(count) * sz;
        let base = self.desc.boff[binding as usize];
        if blob.iter().all(|b| *b == 0) {
            let buf = self.desc.dbuf0.buf;
            return self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, buf, base, total, 0) });
        }
        let chunk = (STAGE_SIZE / sz) * sz;
        let mut done = 0;
        while done < total {
            let n = chunk.min(total - done);
            for i in 0..(n / sz) {
                unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), self.desc.stage.ptr.add((i * sz) as usize), sz as usize) };
            }
            let (sb, db) = (self.desc.stage.buf, self.desc.dbuf0.buf);
            self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: base + done, size: n }]) })?;
            done += n;
        }
        Ok(())
    }

    /// Every descriptor starts as a null descriptor (robustness2) so a read of a slot the replay never wrote returns 0
    /// instead of faulting the GPU; samplers start as a default sampler.
    fn null_fill(&mut self) -> Result<(), String> {
        let counts = desc_counts(self.cfg.heap_slots);
        for (b, &cnt) in counts.iter().enumerate() {
            let blob = if b < 2 { self.img_blob(b as u32, vk::ImageView::null()) } else { self.buf_blob(b as u32, 0, 0, vk::Format::UNDEFINED) };
            self.desc.null_blobs[b] = blob;
            self.fill_array(b as u32, cnt, &blob)?;
        }
        self.desc_ctx_reset(); self.null_fill_as()?;
        let s = self.make_sampler(None, false)?;
        self.desc.heap_samplers.push(s);
        let blob = self.sampler_blob(s);
        let sz = blob.len();
        let mut all = Vec::with_capacity(2048 * sz);
        for _ in 0..2048 {
            all.extend_from_slice(&blob);
        }
        unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), self.desc.stage.ptr, all.len()) };
        let (sb, db) = (self.desc.stage.buf, self.desc.dbuf1.buf);
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: all.len() as u64 }]) })?;
        Ok(())
    }

    pub(crate) fn one_shot_timed(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<(), String> {
        self.flush_held();
        self.drain_submits();
        let t0 = crate::tick::Tick::now();
        let r = self.d.one_shot(f);
        self.pf("wait: one_shot submit+idle (image init/upload)", t0);
        r
    }

    /// Records setup work (image init, uploads, GPU fills): live, into the setup command buffer
    /// that goes ahead of the next batch, with a full barrier before the first piece; otherwise one
    /// submission, waited for, as before. `kind` is a `gpuprof::SETUP_*` class (the profile's split).
    pub(crate) fn record_setup(&mut self, kind: &'static str, f: impl FnOnce(&Dev, vk::CommandBuffer)) -> Result<(), String> {
        self.record_setup_piece(Some(kind), f)
    }

    /// [`Self::record_setup`] with nothing to record: makes sure a setup buffer is open, so a
    /// submission goes ahead of the next batch.
    pub(crate) fn open_setup(&mut self) -> Result<(), String> {
        self.record_setup_piece(None, |_, _| {})
    }

    fn record_setup_piece(&mut self, kind: Option<&'static str>, f: impl FnOnce(&Dev, vk::CommandBuffer)) -> Result<(), String> {
        if !self.live {
            return self.one_shot_timed(|cb| f(&self.d, cb));
        }
        let t0 = crate::tick::Tick::now();
        let cb = match self.sync.setup {
            Some(cb) => cb,
            None => {
                let ta = crate::tick::Tick::now();
                // A setup buffer the GPU is done with, reset with its command-stream memory kept
                // (cbpool.rs), else a new one.
                let cb = self.vk.alloc_real()?;
                self.pf("rec:  setup command buffer allocated and begun", ta);
                self.sync.setup = Some(cb);
                self.sync.setup_ops = 0;
                self.setup_span_open(cb, kind.unwrap_or(crate::gpuprof::SETUP_OTHER));
                cb
            },
        };
        // Before the first piece: earlier batches (which may still sample the old contents) are
        // done with the images. Pieces write different images (a clear only goes to an image no
        // fill covers), so no barrier between them; the fills' phases have theirs (`take_setup`).
        if self.sync.setup_ops == 0 {
            self.barrier_all(cb);
        }
        if let Some(kind) = kind {
            self.setup_span(cb, kind);
        }
        f(&self.d, cb);
        self.sync.setup_ops += 1;
        self.pf("rec: setup work (image init/upload/fills)", t0);
        Ok(())
    }

    /// Frees command buffers of finished batches, drains expired [`ImgPool`] entries, and parks or
    /// destroys retired images whose `(gfx, comp)` retirement epoch has completed (`#264`).
    pub(crate) fn retire(&mut self) {
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        let comp_done = if self.sync.compute_serial > 0 {
            unsafe { self.d.dev.get_semaphore_counter_value(self.compute_timeline) }.unwrap_or(0)
        } else {
            0
        };
        self.sync.done_serial = self.sync.done_serial.max(done);
        self.sync.compute_done_serial = self.sync.compute_done_serial.max(comp_done);
        if let Some(sh) = &self.srvshadow {
            sh.set_compute_done(self.sync.compute_done_serial);
        }
        let done_epoch = state::TimelineEpoch::new(done, comp_done);
        let async_done = if self.d.async_pool.is_some() { unsafe { self.d.dev.get_semaphore_counter_value(self.d.async_timeline) }.unwrap_or(0) } else { 0 };
        if let Some((apool, _, _)) = self.d.async_pool
            && !self.sync.async_inflight.is_empty()
        {
            let mut freed = Vec::new();
            let mut keep = Vec::with_capacity(self.sync.async_inflight.len());
            for (s, cb) in std::mem::take(&mut self.sync.async_inflight) {
                if s <= async_done {
                    freed.push(cb);
                } else {
                    keep.push((s, cb));
                }
            }
            self.sync.async_inflight = keep;
            if !freed.is_empty() {
                unsafe { self.d.dev.free_command_buffers(apool, &freed) };
            }
        }
        if let Some(cpool) = self.d.title_compute_pool
            && !self.sync.compute_inflight.is_empty()
        {
            let mut keep = Vec::with_capacity(self.sync.compute_inflight.len());
            for (s, cbs) in std::mem::take(&mut self.sync.compute_inflight) {
                if s <= comp_done {
                    self.vk.compute_ledger.free(&self.d.dev, cpool, &cbs, comp_done);
                } else {
                    keep.push((s, cbs));
                }
            }
            self.sync.compute_inflight = keep;
        }
        self.lat_collect(done);
        self.fill_clock_collect(done);
        let mut keep = vec![];
        for (s, cbs) in std::mem::take(&mut self.sync.inflight) {
            if s <= done {
                // Taped ones are the recording threads' (they reuse them, tape.rs). Setup buffers are
                // kept for the next setup work (cbpool.rs).
                self.vk.ledger.free(&self.d.dev, self.d.pool, &cbs, done);
            } else {
                keep.push((s, cbs));
            }
        }
        self.sync.inflight = keep;
        self.cb_notes();
        self.trim_pool();
        let mut keep = vec![];
        for (ep, bufs) in std::mem::take(&mut self.sync.inflight_temps) {
            if ep.is_reached(done_epoch) {
                for b in bufs {
                    self.d.free_buf(b);
                }
            } else {
                keep.push((ep, bufs));
            }
        }
        self.sync.inflight_temps = keep;
        if let Some((_, r)) = self.res.fill_ring.as_mut() {
            r.retire_dual(done, async_done);
        }
        self.desc.exact.retire(done_epoch);
        if let Some(accel_fn) = &self.accel_fn {
            unsafe { self.rtas.destroy_retired(&self.d.dev, accel_fn, done_epoch) };
        }
        self.res.arena.take_made(self.sync.serial + 1);
        if let Some((_, r)) = self.res.run_ring.as_mut() {
            r.retire(done);
        }
        if let Some((_, r)) = self.res.upload_ring.as_mut() {
            r.retire(done);
        }
        let mut freed_arena = false;
        for (image, piece) in self.res.img_pool.drain_expired(std::time::Instant::now()) {
            unsafe { self.d.dev.destroy_image(image, None); }
            self.res.arena.free(piece);
            freed_arena = true;
        }
        if self.res.retired.iter().any(|r| r.0.is_reached(done_epoch)) {
            // In place, so the list keeps its capacity: a partition into two new Vecs was a fresh
            // allocation per retire, 10 % of the renderer's minor faults (streaming.md, hand-off 4).
            let passed: Vec<_> = self.res.retired.extract_if(.., |r| r.0.is_reached(done_epoch)).collect();
            for (_, views, img) in passed {
                unsafe {
                    for v in views {
                        self.d.dev.destroy_image_view(v, None);
                    }
                }
                if let Some(i) = img {
                    self.res.life.image_freed(i.image);
                    self.bump_tex_epoch();
                    let live_key = self.res.img_pool.take_live_key(i.image);
                    let piece = self.res.arena_of.remove(&i.image);
                    // INVARIANT (#195): Only park retired images whose retire_serial <= done and
                    // whose backing arena block is ready (`b.ready <= done`, O5); non-live,
                    // own-memory, linear-in-place, depth twins, or unready-block images fall
                    // through to normal destruction.
                    if self.live
                        && i.mem == vk::DeviceMemory::null()
                        && let Some(k) = live_key
                        && let Some(p) = piece
                        && self.res.arena.block_ready(p.0).is_some_and(|r| r <= done)
                    {
                        let is_vram = self.device_local(k.mem_ty);
                        for (ev_img, ev_piece) in self.res.img_pool.park(k, i.image, p, is_vram, std::time::Instant::now()) {
                            unsafe { self.d.dev.destroy_image(ev_img, None); }
                            self.res.arena.free(ev_piece);
                            freed_arena = true;
                        }
                    } else {
                        self.res.pins.unpin_linear_image(i.image);
                        unsafe {
                            self.d.dev.destroy_image(i.image, None);
                            if i.mem != vk::DeviceMemory::null() {
                                self.d.dev.free_memory(i.mem, None);
                            }
                        }
                        if let Some(p) = piece {
                            self.res.arena.free(p);
                            freed_arena = true;
                        }
                    }
                }
            }
        }
        let high_pressure = self.device_local_pressure();
        if freed_arena && self.reclaim_arena_with_pool(done, high_pressure) > 0 {
            self.res.room_at.0 = self.res.room_at.0.checked_sub(std::time::Duration::from_secs(1)).unwrap_or(self.res.room_at.0);
        }
    }

    /// Before an op: applies queued descriptor/stride writes in command order (staging copy + barriers),
    /// or a global barrier when only a previous op's writes are the hazard.
    /// Returns the command buffer to record the op into (precise mode may start a new epoch).
    pub(crate) fn pre_op(&mut self, cb: vk::CommandBuffer, class: &'static str) -> vk::CommandBuffer {
        // (#276) `pre_op_precise` takes `sync.clear_att`.
        let clear_att = if self.prof_tags.unread.armed() { self.sync.clear_att } else { None };
        // An indirect op leaves the pass to the draw or dispatch it issues when its clamp runs
        // out of line (precise: the epoch's prologue).
        let keeps = class == "op: draw" || (self.sync.precise && class == INDIRECT_CLASS);
        if self.sync.pass_open.is_some() && (!keeps || !self.same_pass()) {
            self.end_pass(cb);
        }
        // INVARIANT (#336): Only emit the `gpuprof` sync mark when `pre_op_precise`/`pre_op_inner`
        // or `exact_copy_due` will actually emit barriers or copies for `class`; checking
        // `pending.any()` unconditionally fires on persistent `pending.to_other` and inflates
        // `gpuprof mode=op` with empty `ALL_COMMANDS` timestamp pairs.
        if self.marks_on && self.pre_op_has_sync_work(class) {
            self.mark(cb, "sync: barriers + descriptor copies");
        }
        let cb = if self.sync.precise { self.pre_op_precise(cb, class) } else { self.pre_op_inner(cb); cb };
        // Copies of unaligned views the op reads, after the descriptor writes and barriers above.
        self.exact_copy_due(cb);
        // INVARIANT (#345): When an indirect clamp is deferred to the clamp prologue (`precise ||
        // direct`), `execute_indirect` emits no GPU commands on `cb` before `draw_call`/`dispatch_call`
        // stamps its own mark; omit the empty `INDIRECT_CLASS` `ALL_COMMANDS` timestamp pair.
        if crate::sync::pre_op_needs_op_mark(class, self.sync.precise || self.sync.direct) {
            if self.prof_tags.unread.armed() {
                // (#276) The op's timestamp is the next mark made.
                self.unread_op(class, self.marks.len(), clear_att);
            }
            self.mark(cb, class);
        }
        self.hot_counts.inc_pre_op();
        cb
    }

    /// Whether the open pass is the one the list's next draw needs: the same targets and the same
    /// shading-rate attachment (a pass takes it only at `vkCmdBeginRendering`, #214).
    pub(crate) fn same_pass(&self) -> bool {
        let want = crate::dev::vrs::want_attachment(self.rec.vrs_att, &self.d.vrs, crate::config_overlay::vrs_mode());
        self.sync.pass_open.as_ref().is_some_and(|(t, d, _, v, _)| *t == self.rec.targets && *d == self.rec.depth_target && crate::dev::vrs::same_attachment(want, v))
    }

    pub(crate) fn end_pass(&mut self, cb: vk::CommandBuffer) {
        if let Some((_, _, _, _, opt_imgs)) = self.sync.pass_open.take() {
            unsafe {
                self.vk.cmd_end_rendering(cb);
                if self.d.has_debug_labels() {
                    self.vk.cmd_end_debug_label(cb);
                }
                // INVARIANT (#313): Return opt_layout color targets to canonical resting layout
                // (SHADER_READ_ONLY_OPTIMAL) immediately after vkCmdEndRendering.
                if !opt_imgs.is_empty() {
                    let (bars, n) = opt_imgs.end_barriers();
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&bars[..n]);
                    self.vk.cmd_pipeline_barrier2(cb, &dep);
                }
            }
            if self.marks_on {
                self.prof_tags.notify_end_pass();
            }
        }
    }

    fn pre_op_inner(&mut self, cb: vk::CommandBuffer) {
        if self.desc.pending.is_empty() {
            if self.sync.dirty {
                self.barrier_all(cb);
                self.sync.dirty = false;
            }
            return;
        }
        let total: u64 = self.desc.pending.iter().map(|w| u64::from(w.len)).sum();
        if self.desc.stage_head + total > STAGE_SIZE {
            self.note("descriptor staging ring overflow (writes dropped)", || format!("{total} bytes"));
            self.desc.pending.clear();
            return;
        }
        let mut by_buf: HashMap<vk::Buffer, Vec<vk::BufferCopy>> = HashMap::new();
        for w in std::mem::take(&mut self.desc.pending) {
            let at = self.desc.stage_head;
            unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), self.desc.stage.ptr.add(at as usize), w.len as usize) };
            self.desc.stage_head += u64::from(w.len);
            let v = by_buf.entry(w.buf).or_default();
            match v.last_mut() {
                Some(l) if l.src_offset + l.size == at && l.dst_offset + l.size == w.off => l.size += u64::from(w.len),
                _ => v.push(vk::BufferCopy { src_offset: at, dst_offset: w.off, size: u64::from(w.len) }),
            }
        }
        unsafe {
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&pre));
            for (buf, regions) in by_buf {
                self.vk.cmd_copy_buffer(cb, self.desc.stage.buf, buf, &regions);
            }
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT)];
            self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&post));
        }
        self.sync.dirty = false;
    }

    /// Binds pipeline and descriptor buffers, skipping what this command buffer already has bound.
    pub(crate) fn bind_cached(&mut self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        let i = usize::from(bp == vk::PipelineBindPoint::COMPUTE);
        if self.sync.bound.0 != cb {
            self.sync.bound = (cb, [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]);
            self.sync.desc_bound = [false; 2];
            self.sync.last_quad = None;
            self.rec.list_state.set.cb = vk::CommandBuffer::null();
        }
        unsafe {
            if self.sync.bound.1[i] != pipeline {
                self.vk.cmd_bind_pipeline(cb, bp, pipeline);
                self.sync.bound.1[i] = pipeline;
            }
        }
        if !self.sync.desc_bound[i] {
            self.bind_descriptors(cb, bp, layout);
            self.sync.desc_bound[i] = true;
            self.sync.bound.2[i] = layout;
        } else if !self.vk.desc.has(cb, i) {
            // The cache says bound, the command buffer has no bind (desccheck.rs `Bound`): RADV would
            // run the shader with whatever set pointer its user SGPR held. Counted; bound now.
            // Our own cache disagreeing with the command buffer: a rule-32c invariant error.
            umem::loud::invariant("title draw/dispatch without descriptor buffers bound in its command buffer", || format!("vkback: {cb:?} bind point {i} pipeline {:#x}", self.rec.cur_pipeline));
            self.note("title draw/dispatch without descriptor buffers bound in its command buffer (bound now)", || format!("{cb:?} bind point {i}"));
            self.bind_descriptors(cb, bp, layout);
            self.sync.bound.2[i] = layout;
        } else if self.sync.bound.2[i] != layout {
            // Sets 0 & 1 and the 256-byte push-constant range are identical across every title
            // pipeline layout, so only set 2's embedded immutable samplers change on a layout switch.
            unsafe { self.vk.bind_embedded_samplers(cb, bp, layout) };
            self.sync.bound.2[i] = layout;
        }
    }

    fn bind_descriptors(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout) {
        // Both descriptor buffers, sets 0 and 1 at their starts, set 2's embedded samplers (tape.rs `Op::BindDescriptors`).
        unsafe { self.vk.bind_descriptor_buffers(cb, bp, layout, [self.desc.dbuf0.addr, self.desc.dbuf1.addr]) };
    }

    /// Title memory `[addr, addr + len)` as one GPU range (`TitleMemory::locate_span`). When the range runs past the
    /// run of its buffer object, the bytes past the run are not the title's next bytes: counted as `what` (rule 5).
    /// The caller must then bind or use at most `remaining` bytes, or refuse the operation; a caller that reads by
    /// raw device address past the run reads another object's bytes (spans review #8, #9).
    pub(crate) fn span(&mut self, addr: u64, len: u64, what: &'static str) -> Option<umem::GpuLocation> {
        let l = self.tm.as_ref().and_then(|t| t.locate_span(addr, len))?;
        if l.remaining < len {
            self.note(what, || format!("{addr:#x}+{len:#x} run {:#x}", l.remaining));
        }
        Some(l)
    }

    /// A placed footprint's bytes as one GPU range (`span`): from its first byte to the last row's last byte (the
    /// last row has no padding to the pitch). `None`, counted, when it is not committed (`uncommitted`) or when its
    /// run ends before the footprint does (`what`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn footprint_span(&mut self, addr: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32, what: &'static str, uncommitted: &'static str) -> Option<umem::GpuLocation> {
        let len = copysub::footprint_len(format, width, height, depth, row_pitch);
        let Some(l) = self.span(addr, len, what) else {
            self.note(uncommitted, || format!("{addr:#x}"));
            return None;
        };
        (l.remaining >= len).then_some(l)
    }

    // ---- images ------------------------------------------------------------------

    pub fn set_texture_provider(&mut self, p: TexProvider) {
        self.res.tex = Some(p);
    }

    /// Records the prepared fills into the setup work at once (a full fill ring flushes the setup
    /// work, which must then hold every fill prepared so far) and hands their buffers to it.
    pub(crate) fn record_fills(&mut self, work: &mut Vec<FillWork>, temps: &mut Vec<Buf>) {
        let w = std::mem::take(work);
        if let Err(e) = self.gpu_fill_submit(w) {
            self.note("texture fill on the GPU failed", || e);
        }
        for t in std::mem::take(temps) {
            self.release_temp(t);
        }
    }

    /// A temporary buffer the recorded setup work reads: freed with the setup's batch (live), or
    /// now (the setup was submitted and waited for).
    pub(crate) fn release_temp(&mut self, b: Buf) {
        if self.live && (self.sync.setup.is_some() || !self.sync.setup_fills.is_empty()) {
            self.sync.setup_temps.push(b);
        } else if self.live {
            // The job that reads it was sent already (a full job flushes itself): with its serial.
            self.sync.inflight_temps.push((state::TimelineEpoch::gfx_only(self.sync.serial), vec![b]));
        } else {
            self.d.free_buf(b);
        }
    }

    /// Fallback: the object's host.bin record (footprint layout).
    pub(crate) fn upload_host(&mut self, id: u64, img: &Img) -> Result<(), String> {
        let Some(t) = self.host.textures.iter().find(|t| t.resource == id && t.which == 0) else { return Ok(()) };
        let mut data = hostbin::read_data(&self.host_path, self.host.packed, t).map_err(|e| e.to_string())?;
        // Test hook: VKB_FILL=0xRES=value replaces an R32_FLOAT texture's contents with a constant ramp.
        if let Ok(f) = crate::envc!("VKB_FILL")
            && let Some((r, v)) = f.split_once('=')
                && u64::from_str_radix(r.trim_start_matches("0x"), 16) == Ok(id) && img.bpp == 4 {
                    let v: f32 = v.parse().unwrap_or(0.5);
                    let w = img.desc.width as usize;
                    for (i, c) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        c.copy_from_slice(&(v * (1.0 + (i % w) as f32 / w as f32) / 2.0).to_le_bytes());
                    }
                }
        let st = self.d.buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), st.ptr, data.len()) };
        let mut regions = vec![];
        let mut unmapped = None;
        for (k, fp) in t.footprints.iter().enumerate() {
            let (mip, layer) = (k as u32 % img.mips, k as u32 / img.mips);
            let Some((_, bpp)) = fmt::dxgi(fp.format, img.depth) else {
                unmapped = Some(fp.format);
                continue;
            };
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(fp.offset)
                    .buffer_row_length(if fmt::is_bc(img.fmt) { fp.row_pitch / bpp * 4 } else { fp.row_pitch / bpp })
                    .buffer_image_height(fp.height)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect_of(img.fmt, false)).mip_level(mip).base_array_layer(layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: fp.width, height: fp.height, depth: fp.depth }),
            );
        }
        if let Some(f) = unmapped {
            self.fail("host.bin footprint format unmapped", || format!("{f}"));
        }
        let (sb, image, opt_layout) = (st.buf, img.image, img.opt_layout);
        if self.prof_tags.unread.armed() {
            use ash::vk::Handle;
            self.prof_tags.unread.upload(image.as_raw(), data.len() as u64);
        }
        let r = self.record_setup(crate::gpuprof::SETUP_UPLOADS, |d, cb| unsafe {
            if opt_layout {
                let to_dst = crate::optlayout::to_transfer_dst(image, false);
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst)));
            }
            d.dev.cmd_copy_buffer_to_image(cb, sb, image, crate::optlayout::transfer_dst_layout(opt_layout), &regions);
            if opt_layout {
                let to_rest = crate::optlayout::from_transfer_dst(image);
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
            }
        });
        self.release_temp(st);
        r
    }

    pub(crate) fn build_pipeline(&mut self, id: u64) -> Result<(), pipewait::NotMade> {
        use pipewait::{Being, NotMade};
        if self.pipes.warm_started.remove(&id) {
            self.pf_count("warm: a draw's pipeline was started early (built or being made)");
        }
        if self.pipes.built.contains_key(&id) {
            return Ok(());
        }
        if self.pipes.hold.is_stuck(id) {
            // Given up before: not waited for again (pipewait.rs `stuck_draw`).
            return self.stuck_draw(id);
        }
        // A draw wants it: its key goes on the warm-up list for the next run.
        if let Some(k) = self.pipes.pipelines.get(&id).and_then(|info| warm::key(info, &self.cfg.shaders)) {
            self.warm_used(k);
        }
        self.store_used(id);
        let wait = !(self.live && self.pipes.pipelines.get(&id).is_some_and(pipewait::allow_async_pso));
        if wait { self.hold_want(id); } else {
            self.collect_made(std::time::Duration::ZERO);
            if self.pipes.built.contains_key(&id) { return Ok(()); }
        }
        let t0 = crate::tick::Tick::now();
        let mut r = self.build_pipeline_inner(id, wait);
        if wait && r == Err(NotMade::Being(Being::AgainWithoutRect)) {
            r = self.build_pipeline_inner(id, true);
        }
        self.wait_over();
        self.pf("build: pipeline (translate lookup + vkCreate)", t0);
        self.finish_build_pipeline(id, wait, r)
    }

    /// Wait once a draw asks for it.
    pub(crate) fn build_pipeline_inner(&mut self, id: u64, wait: bool) -> Result<(), pipewait::NotMade> {
        if let Some(e) = self.pipes.pipe_failed.get(&id) {
            return Err(pipewait::NotMade::Failed(e.clone()));
        }
        if self.pipes.making.contains_key(&id) {
            if !wait {
                return Ok(());
            }
            // Queued by the warm-up and still waiting for a worker: first in line now.
            if let Some(w) = self.pipes.workers.as_ref() {
                w.promote(id);
            }
            return self.wait_made(id);
        }
        let info = self.pipes.pipelines.get(&id).ok_or("pipeline object unknown")?.clone();
        // Live: shaders not translated yet are translated on background threads (translate-dir and
        // dxil-spirv are processes, 0.1-1 s each). A draw waits for them until they are done
        // (pipewait.rs: no drops): boxon-gpu-vk translates on the worker that makes the pipeline
        // (pipeline/host.rs:502-504 `s.translated()?` in `HostPipeline::new`) and `ready` drops past
        // `wait_budget` (pipeline/make.rs:352-401, 433-490); vkback does not drop (pipewait.rs).
        if self.live {
            while self.translations_pending(&info, wait)? {
                if !wait || !self.wait_translation("wait: shaders translating") {
                    return Err(pipewait::NotMade::Being(pipewait::Being::Translating));
                }
            }
        }
        let rect_gs = if self.pipes.rect_refused.contains(&id) { None } else { self.rect_stage(&info, wait)? };
        self.pipes.building = id;
        let mut trs = vec![];
        let mut stages = vec![];
        for (stage, idx) in &info.shaders {
            let (cstage, hash) = self.cfg.shaders[*idx as usize].clone();
            let t1 = crate::tick::Tick::now();
            // Live without the mesh debug patch: the interface only, from memory (no file is read
            // here); the maker reads the SPIR-V on its own thread (`pipejob::Code::Db`). An entry
            // a maker found unusable meanwhile is being made again: not ready.
            let in_place = self.live && crate::envc!("VKB_MSDEBUG").is_err();
            let tr = if in_place { self.cfg.tools.ready(&cstage, &hash).map(|t| (*t).clone()).ok_or(pipewait::NotMade::Being(pipewait::Being::Translating))? } else { self.cfg.tools.translate(&cstage, &hash).map_err(|e| format!("{stage} {hash}: {e}"))? };
            self.pf("build:  of which translate lookup (cache read)", t1);
            if let Some(why) = &tr.kept_per_lane {
                umem::loud::fail(
                    "pipeline with a program whose lane branches stayed per lane (lanes that skip them read old scalars, lane writes lost)",
                    || format!("vkback: {stage} {hash}: the wave-wide form was refused: {why}"),
                );
            }
            let st = match stage.as_str() {
                "compute" => vk::ShaderStageFlags::COMPUTE,
                "vertex" => vk::ShaderStageFlags::VERTEX,
                "pixel" => vk::ShaderStageFlags::FRAGMENT,
                "mesh" => vk::ShaderStageFlags::MESH_EXT,
                "amplification" | "task" => vk::ShaderStageFlags::TASK_EXT,
                o => return Err(format!("stage {o} not supported yet").into()),
            };
            let code = if in_place {
                pipejob::Code::Db(self.cfg.tools.clone(), cstage, hash.clone())
            } else {
                let mut code = tr.spirv.clone();
                // VKB_MSDEBUG=1 patches every mesh shader; a list of hash prefixes only those.
                let wanted = crate::envc!("VKB_MSDEBUG").is_ok_and(|v| v == "1" || v.split(',').any(|h| !h.is_empty() && hash.starts_with(h)));
                if st == vk::ShaderStageFlags::MESH_EXT && wanted {
                    match self.patch_mesh_debug(&tr.spirv, &hash) {
                        Ok(c) => code = c,
                        Err(e) => self.note("mesh debug patch failed", || e),
                    }
                }
                pipejob::Code::Words(code)
            };
            stages.push((st, code, tr.waves));
            trs.push(tr);
        }
        if let Some(gs) = &rect_gs {
            stages.push((vk::ShaderStageFlags::GEOMETRY, pipejob::Code::Shared(gs.clone()), None));
        }
        let sampler_key = layout::samplers_key(&trs);
        let layout = self.pipeline_layout(&trs, sampler_key)?;
        let gfx = info.graphics.as_deref().map(|g| {
            let (vbinds, vattrs) = self.vertex_input(g);
            self.pipes.last_vb_slots = vbinds.iter().map(|b| b.binding).collect();
            let (g, notes) = pipestate::host_state(g, self.d.depth_bounds, self.d.conservative);
            for (what, ex) in notes {
                self.note(what, || format!("pipeline {id:#x}: {ex}"));
            }
            pipejob::Gfx { g, vbinds, vattrs }
        });
        let part = PartPipe { vb_slots: std::mem::take(&mut self.pipes.last_vb_slots), vb_floats: std::mem::take(&mut self.pipes.last_vb_floats), rect_gs: rect_gs.is_some(), trs, layout };
        self.pipes.making_n += 1;
        let job = pipejob::Job { id, n: self.pipes.making_n, stages, layout, sampler_key, gfx };
        if self.live {
            // Live: made by the workers; a draw waits for it (`wait_made`, no drops).
            if self.pipes.workers.is_none() {
                // All the busy count made, the play count at work (pipewait `workers_busy`).
                self.pipes.workers = Some(pipejob::Workers::new(&self.d.dev, self.pipes.pcache, self.pipes.gpl.clone(), pipejob::busy_threads(), pipejob::play_threads()));
                self.hold_workers_made();
            }
            match self.pipes.workers.as_ref().unwrap().send(job, wait) {
                Ok(()) => {
                    self.pipes.pipe_stats.0 += 1;
                    self.pipes.making.insert(id, (self.pipes.making_n, part));
                    return if wait { self.wait_made(id) } else { Ok(()) };
                }
                Err(job) => {
                    // Made here, on the renderer: a stall like the waits (`overlay_tick`).
                    self.overlay_tick();
                    return self.pipe_made(id, pipejob::make_gpl(&self.d.dev, self.pipes.pcache, self.pipes.gpl.as_deref(), &job), part);
                }
            }
        }
        let r = pipejob::make_gpl(&self.d.dev, self.pipes.pcache, self.pipes.gpl.as_deref(), &job);
        self.pipe_made(id, r, part)
    }

    /// A pipeline is made (or failed): into `built`, or noted failed (not tried again).
    pub(crate) fn pipe_made(&mut self, id: u64, r: Result<vk::Pipeline, String>, part: PartPipe) -> Result<(), pipewait::NotMade> {
        match r {
            Ok(pipeline) => {
                let PartPipe { vb_slots, vb_floats, rect_gs, mut trs, layout } = part;
                for t in &mut trs {
                    t.spirv = Vec::new();
                }
                let has_root_uav = trs.iter().any(|t| t.roots.iter().any(|(c, _)| *c == 'u'));
                if self.d.has_debug_labels()
                    && let Some(name) = self.object_names.get(&id)
                {
                    self.d.set_object_name(vk::Handle::as_raw(pipeline), vk::ObjectType::PIPELINE, name);
                }
                self.pipes.built.insert(id, Pipe { pipeline, vb_slots: vb_slots.into(), vb_floats, rect_gs, has_root_uav, trs: std::sync::Arc::new(trs), layout });
                Ok(())
            }
            Err(e) => {
                let _ = part;
                if part.rect_gs {
                    // Made again without the geometry stage at its next draw (the rectangles then
                    // fall back, noted at the draw).
                    self.note("pipeline refused with the rectangle geometry stage (made again without it)", || format!("{id:#x}: {e}"));
                    self.pipes.rect_refused.insert(id);
                    return Err(pipewait::NotMade::Being(pipewait::Being::AgainWithoutRect));
                }
                if self.live {
                    self.pipes.pipe_failed.insert(id, e.clone());
                }
                Err(pipewait::NotMade::Failed(e))
            }
        }
    }

    /// Pipeline layout whose set 2 holds this pipeline's static samplers (s0..s8 as its shaders
    /// declare them; `layout::pipeline_layout_for`).
    fn pipeline_layout(&mut self, trs: &[Translated], sampler_key: [u8; 16]) -> Result<vk::PipelineLayout, String> {
        let key = (sampler_key, crate::config_overlay::mip_lod_bias().to_bits());
        if let Some(&(layout, _, _)) = self.pipes.layouts.get(&key) {
            return Ok(layout);
        }
        let made = layout::pipeline_layout_for(&self.d, self.desc.set_layouts, trs)?;
        let pl = made.0;
        self.pipes.layouts.insert(key, made);
        Ok(pl)
    }

    /// A D3D12 sampler (static description or heap sampler) as a Vulkan sampler (`layout::sampler`).
    pub(crate) fn make_sampler(&self, q: Option<&shader::SamplerDesc>, border_enum: bool) -> Result<vk::Sampler, String> {
        let _ = border_enum;
        layout::sampler(&self.d, q)
    }

    /// The pipeline's input layout as Vulkan bindings (one per slot, stride set at draw time) and
    /// attributes (location = the vertex shader's input register, from its container's signature).
    fn vertex_input(&mut self, g: &frame::gfx::GraphicsState) -> (Vec<vk::VertexInputBindingDescription>, Vec<vk::VertexInputAttributeDescription>) {
        if g.inputs.is_empty() {
            return (vec![], vec![]);
        }
        let sig = self.vs_signature();
        let (binds, attrs, vb_floats, fails) = pipestate::vertex_input_from(g, sig.as_deref());
        self.pipes.last_vb_floats |= vb_floats;
        for (what, detail) in fails {
            self.fail(what, || detail);
        }
        (binds, attrs)
    }

    /// The input signature of the vertex shader of the pipeline being built.
    fn vs_signature(&self) -> Option<Vec<(String, u32, u32, u32)>> {
        let info = self.pipes.pipelines.get(&self.pipes.building)?;
        let (_, idx) = info.shaders.iter().find(|(s, _)| s == "vertex")?;
        let (cstage, hash) = &self.cfg.shaders[*idx as usize];
        // From the translation's interface in memory (`shader::Translated::inputs`): the container
        // was read here, on the renderer, for every graphics pipeline.
        self.cfg.tools.ready(cstage, hash)?.inputs.clone()
    }

    /// The attachment view a target record names: its format, mip and slices, as the D3D12
    /// path's `RtvRecord::host_desc` makes the host view (an undescribed record: mip 0, slice 0,
    /// the resource's format). Returns the view, the mip's extent and the layers it covers.
    pub(crate) fn attach_view(&mut self, t: &TargetRef) -> Result<(vk::ImageView, vk::Extent2D, u32), String> {
        self.touch_target(t.resource);
        let (image, fmt, mip, layer, layers, ext, aspect) = self.target_sub(t)?;
        let ty = if layers > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let key = (ViewKey { image, ty, fmt, mip, mips: 1, layer, layers, min_lod: 0, comps: 0 }, aspect.as_raw());
        if let Some(&v) = self.res.attach_cache.get(&key) {
            return Ok((v, ext, layers));
        }
        // The view's usage is its attachment use only, as vkd3d-proton's RTV and DSV views (resource.c:8892,
        // 9008, through `vkd3d_setup_texture_view`'s VkImageViewUsageCreateInfo, 5834): inherited, a storage
        // image's STORAGE usage is invalid on a view in a format without storage (an sRGB target view, also of
        // the sRGB images `storage_needs_extended_usage` gives STORAGE; VUID-VkImageViewCreateInfo-usage-02275).
        let only = if aspect.contains(vk::ImageAspectFlags::COLOR) { vk::ImageUsageFlags::COLOR_ATTACHMENT } else { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(only);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(ty)
            .format(fmt)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).base_mip_level(mip).level_count(1).base_array_layer(layer).layer_count(layers))
            .push_next(&mut usage);
        let v = unsafe { self.d.dev.create_image_view(&ci, None) }.map_err(|e| e.to_string())?;
        self.res.attach_cache.insert(key, v);
        self.res.attach_of.entry(image).or_default().push(key);
        Ok((v, ext, layers))
    }

    /// What a target record names of its image: (image, view format, mip, first layer, layers,
    /// the mip's extent, aspects).
    #[allow(clippy::type_complexity)]
    pub(crate) fn target_sub(&self, t: &TargetRef) -> Result<(vk::Image, vk::Format, u32, u32, u32, vk::Extent2D, vk::ImageAspectFlags), String> {
        let resource = t.resource;
        let img = self.res.images.get(&resource).ok_or_else(|| format!("target {resource:#x} has no image"))?;
        let (mut mip, mut layer, mut layers) = (0, 0, 1);
        let mut fmt = img.fmt;
        if let Some(d) = t.desc {
            (mip, layer, layers) = viewdesc::target(t.depth, &d);
            // The view's format where it is the image's size class (MUTABLE_FORMAT images);
            // depth images keep their own (the D3D12 path's DSV formats map to the same).
            if d[0] != 0 && !img.depth
                && let Some((f, bpp)) = fmt::dxgi(pc_format(d[0]), false)
                    && bpp == img.bpp {
                        fmt = f;
                    }
        }
        let mip = mip.min(img.mips.saturating_sub(1));
        let total = if img.desc.dimension == 4 { u32::from(img.desc.depth_or_array).max(1) >> mip } else { img.layers }.max(1);
        let layer = layer.min(total - 1);
        let layers = if layers == 0 || layers == u32::MAX { total - layer } else { layers.min(total - layer) }.max(1);
        let ext = vk::Extent2D { width: ((img.desc.width as u32) >> mip).max(1), height: (img.desc.height >> mip).max(1) };
        Ok((img.image, fmt, mip, layer, layers, ext, aspect_of(img.fmt, true)))
    }

    pub(crate) fn barrier_all(&self, cb: vk::CommandBuffer) {
        let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        unsafe { self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[b], &[], &[]) };
    }

    /// Bumps the texture/view invalidation epoch so [`viewcache::ViewBlobCache`] drops stale texture entries (`#197`).
    #[inline]
    pub(crate) fn bump_tex_epoch(&mut self) {
        self.desc.tex_epoch = self.desc.tex_epoch.wrapping_add(1);
    }
}
