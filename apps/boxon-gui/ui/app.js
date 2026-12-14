const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const appWindow = window.__TAURI__.window?.getCurrentWindow?.();

const state = {
  view: "library",
  config: null,
  library: { entries: [], skipped: [] },
  hardware: { gpus: [], selected_gpu: null, checks: [] },
  launchStatus: { status: { kind: "Idle" }, label: "Ready", active: false },
  warmProgress: { active: false, title_name: "", stage: "", files_done: 0, files_total: 0, shaders_done: 0, shaders_total: 0, current_file: "", detail: "", finished_ok: null, elapsed_secs: 0 },
  resolvedCacheDir: "",
  liveLogDir: "",
  osArch: "",
  appVersion: "",
  selectedTitleId: null,
  titleOverride: { fps_limit: null, render_scale: null },
  artUrls: new Map(), // key: `${titleId}:${kind}` -> objectURL | ""
  saves: { root: "", backupDir: "", importSrc: "", importSlot: "slot_01", containers: [] },
  profile: { path: "", doc: null, feedback: "" },
  confirmClearCache: false,
  busy: { library: false, hardware: false },
  palette: { open: false, query: "", activeIdx: 0 },
  launchModal: { open: false, titleId: null, phase: "ask" },
  reportModal: {
    open: false,
    loading: false,
    submitting: false,
    exporting: false,
    autoPrompted: false,
    autoReason: "",
    kind: "bug",
    localReportId: "",
    includeVkLog: true,
    includeSessionLog: true,
    summary: "",
    userNotes: "",
    draft: null,
    submitted: null,
    previewOpen: false,
    error: "",
  },
  updater: {
    checking: false,
    installing: false,
    info: null,
    progress: null,
    result: null,
    error: "",
    bannerDismissed: false,
  },
  logs: [],
  logDrawerOpen: false,
  autoTuneReport: null,
  overlayProfileMode: null,
  toasts: [],
  // Keyboard rebinding (#274): the view from `key_bindings_view`, the slot waiting for a key
  // press, a conflict waiting for "Replace", and the host's own key labels when available.
  keys: { view: null, loading: false, failed: false, capture: null, conflict: null, layoutMap: null },
  // Controllers (#284): the view from `controllers_view` for `profile`, the last device scan,
  // the mapping-file check, the published prompt style, and a running Gamepad API listen.
  ctl: { view: null, loading: false, failed: false, profile: "all", detect: null, detecting: false, dbCheck: null, prompt: null, listen: null, focus: null },
  // #297 calibration step: the device being calibrated, its draft calibration, the browser pad
  // read for the live view, a running capture, and the live loop's frame.
  cal: { device: "all", draft: null, loadedFor: null, loading: false, pad: null, capture: null, frame: null, inFlight: false },
};

function inferOverlayProfileMode(cfg) {
  if (!cfg) return "custom";
  const console = cfg.console_profile || "series-s";
  const rt = cfg.rt_enabled ?? true;
  const quadFades = cfg.quad_sample_fades ?? true;
  // Medium trigger haptics and the dynamic lightbar are the console's own (#222).
  const controllerNative =
    (cfg.trigger_haptics || "medium") === "medium" && (cfg.controller_lightbar || "dynamic") === "dynamic";
  const xdspReverb = cfg.xdsp_reverb ?? true;
  const presentFilter = cfg.present_filter || "scale";
  const autoScale = cfg.render_scale_auto ?? false;
  const scale = Number(cfg.render_scale ?? 0.67);
  const present = cfg.present_mode || "mailbox";
  const shadow = cfg.shadow_scale || "native";
  const mip = Number(cfg.mip_drop ?? 0);
  const budget = Number(cfg.streaming_budget_mb ?? 0);
  const fpsNative = Boolean(cfg.fps_title_native ?? false);
  const sharpen = Number(cfg.sharpen ?? 0);
  const aniso = cfg.aniso || "off";
  const upscaler = cfg.upscaler || "auto";
  const output = cfg.output_resolution || "";
  // The locked profiles are the console's base hardware spec and nothing else:
  // the title's own render scale, upscaler, frame pacing, sharpening, anisotropy,
  // mips, and shadows. Any tuning knob changed from native means Custom.
  const native =
    rt &&
    quadFades &&
    controllerNative &&
    xdspReverb &&
    presentFilter === "scale" &&
    fpsNative &&
    present === "mailbox" &&
    shadow === "native" &&
    mip === 0 &&
    budget === 0 &&
    sharpen <= 0.05 &&
    aniso === "off" &&
    upscaler === "auto" &&
    (cfg.vrs_mode || "native") === "native" &&
    // #217: the Series profiles lock HDR10 Auto at 1000 nits peak.
    (cfg.hdr_mode || "auto") === "auto" &&
    Number(cfg.hdr_peak_nits ?? 1000) === 1000;
  // Internal render scale and external display output are separate. The game's
  // FSR DLL measures Quality as a 1.5x upscale (0.67 internal): 1280x720 ->
  // 1920x1080 on Series S, 2560x1440 -> 3840x2160 on Series X. `max` (4K
  // internal) is a benchmark preset, not the console's native mode.
  if (native && !autoScale && Math.abs(scale - 0.67) < 0.015) {
    if (console === "series-s" && output === "1920x1080") return "series-s";
    if (console === "series-x" && output === "3840x2160") return "series-x";
  }
  return "custom";
}

let warmTimerInterval = null;
let warmLocalTickStart = null;

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function hintTip(text) {
  return `<span class="hint-tip" tabindex="0" data-tip="${esc(text)}" aria-label="${esc(text)}">?</span>`;
}

function fmtTime(secs) {
  const s = Math.max(0, Math.round(secs || 0));
  const m = String(Math.floor(s / 60)).padStart(2, "0");
  const r = String(s % 60).padStart(2, "0");
  return `${m}:${r}`;
}

function fmtBytes(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function selectedEntry() {
  return state.library.entries.find((e) => e.title_id === state.selectedTitleId) || state.library.entries[0] || null;
}

// Whether the adapter in use lacks VK_KHR_fragment_shading_rate (`boxon config --gpu-json` "vrs": false, #214).
// Unknown (older enumerator, sysfs fallback) leaves the VRS control enabled.
function activeGpuLacksVrs() {
  const hw = state.hardware;
  const gpus = hw.gpus || [];
  const sel = state.config?.gpu_selector || hw.selected_gpu;
  const found = (sel && gpus.find((g) => g.selector === sel || g.name === sel)) || gpus.find((g) => g.usable) || gpus[0];
  return found?.vrs === false;
}

// Whether the display offers no HDR10 surface (`boxon config --gpu-json` "hdr10": false, #217).
// Unknown (older runtime, no display) leaves HDR10 enabled. Inside Gamescope (started with
// --hdr-enabled) the host probe does not describe the nested surface, so it does not lock there.
function displayLacksHdr10(gamescope) {
  return state.hardware?.hdr10 === false && !gamescope;
}

function activeGpuName() {
  const hw = state.hardware;
  if (hw.selected_gpu) {
    const found = hw.gpus.find((g) => g.selector === hw.selected_gpu || g.name === hw.selected_gpu);
    if (found) return found.name;
  }
  const usable = hw.gpus.find((g) => g.usable);
  if (usable) return usable.name;
  return hw.gpus[0]?.name || "No graphics card detected";
}

function allChecksOk() {
  return (state.hardware.checks || []).every((c) => c.ok);
}

function addToast(tone, prefix, body) {
  const id = Date.now() + Math.random();
  state.toasts.push({ id, tone, prefix, body });
  if (state.toasts.length > 4) state.toasts.shift();
  renderToasts();
  if (tone === "ok" || tone === "info" || tone === "warn") {
    const ttlMs = tone === "warn" ? 8000 : 5200;
    setTimeout(() => {
      state.toasts = state.toasts.filter((t) => t.id !== id);
      renderToasts();
    }, ttlMs);
  }
}

function renderToasts() {
  const stack = document.getElementById("toast-stack");
  stack.innerHTML = state.toasts
    .map(
      (t) => `
      <div class="toast ${esc(t.tone)}">
        <div><strong>${esc(t.prefix)}</strong> ${esc(t.body)}</div>
        <button class="toast-close" data-toast-id="${t.id}" aria-label="Dismiss">&times;</button>
      </div>`
    )
    .join("");
  stack.querySelectorAll(".toast-close").forEach((btn) => {
    btn.onclick = () => {
      const id = Number(btn.dataset.toastId);
      state.toasts = state.toasts.filter((t) => t.id !== id);
      renderToasts();
    };
  });
}

async function ensureArt(titleId, kind) {
  const key = `${titleId}:${kind}`;
  if (state.artUrls.has(key)) return state.artUrls.get(key);
  state.artUrls.set(key, "");
  try {
    const buf = await invoke("get_title_art", { titleId, kind });
    if (buf && buf.byteLength > 0) {
      const url = URL.createObjectURL(new Blob([buf], { type: "image/png" }));
      state.artUrls.set(key, url);
      render();
      return url;
    }
  } catch {
    // ignore missing artwork
  }
  return "";
}

async function selectTitle(titleId) {
  state.selectedTitleId = titleId;
  try {
    state.titleOverride = await invoke("get_title_override", { titleId });
  } catch {
    state.titleOverride = { fps_limit: null, render_scale: null };
  }
  ensureArt(titleId, "splash");
  ensureArt(titleId, "cover");
  render();
}

function applyTheme() {
  const dark = state.config?.dark_theme ?? true;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}

function syncWarmTimer() {
  if (state.warmProgress.active) {
    if (!warmLocalTickStart) {
      warmLocalTickStart = performance.now() - (state.warmProgress.elapsed_secs || 0) * 1000;
    }
    if (!warmTimerInterval) {
      warmTimerInterval = setInterval(() => {
        if (!state.warmProgress.active) {
          clearInterval(warmTimerInterval);
          warmTimerInterval = null;
          warmLocalTickStart = null;
          return;
        }
        state.warmProgress.elapsed_secs = (performance.now() - warmLocalTickStart) / 1000;
        renderWarmOnly();
      }, 250);
    }
  } else {
    if (warmTimerInterval) {
      clearInterval(warmTimerInterval);
      warmTimerInterval = null;
    }
    warmLocalTickStart = null;
  }
}

function warmFraction(wp) {
  if (wp.finished_ok === true) return 1;
  if (wp.files_total === 1 && wp.shaders_total > 0) {
    return Math.min(1, Math.max(0, wp.shaders_done / wp.shaders_total));
  }
  if (wp.files_total > 0) {
    return Math.min(1, Math.max(0, wp.files_done / wp.files_total));
  }
  return null;
}

function buildWarmCardHtml(showStop = true) {
  const wp = state.warmProgress;
  const frac = warmFraction(wp);
  const stageLower = (wp.stage || "").toLowerCase();
  const isPipeline = stageLower.includes("pipeline") || stageLower.includes("compute");

  let countLabel = "Scanning shaders & pipelines...";
  let pct = 0;
  let barClass = "progress-fill";
  if (frac !== null) {
    pct = Math.round(frac * 100);
    if (wp.files_total > 0 && isPipeline) {
      countLabel = `${pct}% · ${wp.files_done}/${wp.files_total} pipelines`;
    } else if (wp.shaders_done > 0 && wp.files_total > 0) {
      countLabel = `${pct}% · ${wp.files_done}/${wp.files_total} files · ${wp.shaders_done} shaders`;
    } else if (wp.files_total > 0) {
      countLabel = `${pct}% · ${wp.files_done}/${wp.files_total} files`;
    } else {
      countLabel = `${pct}%`;
    }
    if (wp.finished_ok === true) barClass += " ok";
    if (wp.finished_ok === false) barClass += " fault";
  } else {
    barClass += " indeterminate";
  }

  const titleText = wp.title_name ? `${wp.stage} — ${wp.title_name}` : wp.stage;
  const subRight = wp.active && wp.current_file ? `Current: ${wp.current_file}` : wp.detail || "";

  return `
    <div class="warm-card">
      <div class="warm-top">
        <div class="warm-stage">${esc(titleText)}</div>
        <div class="warm-right">
          <span class="warm-timer">${fmtTime(wp.elapsed_secs)}</span>
          ${wp.active && showStop ? `<button class="btn btn-danger" data-action="stop" style="height:30px;padding:0 12px;font-size:12px;">Stop</button>` : ""}
        </div>
      </div>
      <div class="progress-track">
        <div class="${barClass}" style="width:${frac !== null ? pct : 38}%"></div>
      </div>
      <div class="warm-sub">
        <span>${esc(countLabel)}</span>
        <span class="mono">${esc(subRight)}</span>
      </div>
    </div>
  `;
}

function renderWarmOnly() {
  const prepSlot = document.getElementById("prep-warm-slot");
  if (prepSlot && (state.warmProgress.active || state.warmProgress.finished_ok !== null)) {
    prepSlot.innerHTML = buildWarmCardHtml(true);
    bindActionButtons(prepSlot);
  }
  const modalSlot = document.getElementById("launch-modal-warm-slot");
  if (modalSlot && state.launchModal.open && state.launchModal.phase === "warming") {
    modalSlot.innerHTML = buildWarmCardHtml(false);
  }
  const dock = document.getElementById("floating-warm-dock");
  const modalWarming = state.launchModal.open && state.launchModal.phase === "warming";
  const showDock = state.view !== "preparation" && state.warmProgress.active && !modalWarming;
  dock.classList.toggle("hidden", !showDock);
  if (showDock) {
    dock.innerHTML = buildWarmCardHtml(true);
    bindActionButtons(dock);
  }
}

function navIcon(id) {
  const icons = {
    library: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>`,
    preparation: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/></svg>`,
    profiles: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20v-6M6 20V10M18 20V4"/></svg>`,
    saves: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/></svg>`,
    settings: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>`,
    problems: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
  };
  return icons[id] || "";
}

function renderSidebar() {
  const inSetup = state.view.startsWith("setup-");
  document.getElementById("app").classList.toggle("setup-mode", inSetup);
  if (inSetup) return;

  const problems = (state.hardware.checks || []).filter((c) => !c.ok).length;
  const navItems = [
    ["library", "Library", 0],
    ["preparation", "Preparation", 0],
    ["profiles", "Overlay & Profiles", 0],
    ["saves", "Saves", 0],
    ["settings", "Settings", 0],
  ];
  if (problems > 0) navItems.push(["problems", "Problems", problems]);

  const nav = document.getElementById("nav-list");
  nav.innerHTML = navItems
    .map(
      ([id, label, badge]) => `
      <button class="nav-item ${state.view === id ? "active" : ""}" data-view="${id}" type="button">
        <span class="nav-item-left">${navIcon(id)}<span>${esc(label)}</span></span>
        ${badge > 0 ? `<span class="nav-badge">${badge}</span>` : ""}
      </button>`
    )
    .join("");
  nav.querySelectorAll(".nav-item").forEach((btn) => {
    btn.onclick = () => {
      state.view = btn.dataset.view;
      render();
    };
  });

  const pill = document.getElementById("sidebar-status-pill");
  const pillText = document.getElementById("sidebar-status-text");
  const kind = state.launchStatus?.status?.kind || "Idle";
  pill.className = "status-pill";
  if (!allChecksOk()) {
    pill.classList.add("status-fault");
    pillText.textContent = "Needs attention";
    pill.style.cursor = "pointer";
    pill.onclick = () => {
      state.view = "problems";
      render();
    };
  } else if (kind === "Warming") {
    pill.classList.add("status-signal");
    pillText.textContent = "Preloading...";
    pill.onclick = null;
  } else if (kind === "Running") {
    pill.classList.add("status-signal");
    pillText.textContent = "Game running";
    pill.onclick = null;
  } else {
    pill.classList.add("status-ok");
    pillText.textContent = "Ready to play";
    pill.onclick = null;
  }

  document.getElementById("sidebar-gpu").textContent = activeGpuName();
  document.getElementById("btn-theme").textContent = state.config?.dark_theme ? "Light" : "Dark";
}

function renderLibrary() {
  const entries = state.library.entries || [];
  const countChip = entries.length
    ? `<span class="chip">${entries.length} title${entries.length === 1 ? "" : "s"}</span>`
    : "";

  const header = `
    <div class="page-header">
      <div class="page-title-group">
        <h1 class="page-title">Library</h1>
        ${countChip}
      </div>
      <div class="header-actions">
        <button class="btn" id="btn-change-lib" type="button">Change folder</button>
        <button class="btn" id="btn-open-lib" type="button">Open folder</button>
        <button class="btn" id="btn-scan-lib" type="button" ${state.busy.library ? "disabled" : ""}>
          ${state.busy.library ? "Scanning..." : "Scan"}
        </button>
      </div>
    </div>
  `;

  if (entries.length === 0) {
    return `${header}
      <div class="panel empty-state">
        <h2>No games found yet</h2>
        <p>Choose the folder containing your unpacked title folders.</p>
        <button class="btn btn-play" id="btn-empty-choose" type="button">Choose library folder</button>
      </div>`;
  }

  const entry = selectedEntry();
  const isActive = state.launchStatus.active;
  const effProfile = (state.config?.console_profile || "series-s") === "series-s" ? "Series S" : "Series X";
  const effNativeFps = state.titleOverride?.fps_limit == null && Boolean(state.config?.fps_title_native);
  const effFps = state.titleOverride?.fps_limit ?? state.config?.fps_limit ?? 60;
  const fpsLabel = effNativeFps ? "Title Native FPS" : effFps === 0 ? "Uncapped FPS" : `${effFps} FPS`;

  const splashUrl = state.artUrls.get(`${entry.title_id}:splash`) || "";
  const coverUrl = state.artUrls.get(`${entry.title_id}:cover`) || "";
  if (!state.artUrls.has(`${entry.title_id}:splash`)) ensureArt(entry.title_id, "splash");
  if (!state.artUrls.has(`${entry.title_id}:cover`)) ensureArt(entry.title_id, "cover");

  const statusBadge = isActive
    ? `<span class="status-pill status-signal"><span class="status-dot"></span>${esc(state.launchStatus.label)}</span>`
    : entry.executable
      ? `<span class="status-pill status-ok"><span class="status-dot"></span>Ready</span>`
      : `<span class="status-pill status-warn"><span class="status-dot"></span>Missing executable</span>`;

  const hero = `
    <section class="hero-banner">
      ${splashUrl ? `<img class="hero-bg" src="${splashUrl}" alt="">` : ""}
      <div class="hero-scrim"></div>
      <div class="hero-content">
        ${
          coverUrl
            ? `<img class="hero-cover" src="${coverUrl}" alt="${esc(entry.display_name)}">`
            : `<div class="hero-cover-fallback">${esc(entry.display_name.slice(0, 2).toUpperCase())}</div>`
        }
        <div class="hero-meta">
          <div class="hero-title-row">
            <h2 class="hero-title">${esc(entry.display_name)}</h2>
            ${statusBadge}
          </div>
          <div class="hero-chips">
            <span class="chip chip-hero mono">ID ${esc(entry.title_id)}</span>
            ${entry.version ? `<span class="chip chip-hero mono">v${esc(entry.version)}</span>` : ""}
            <span class="chip chip-hero">Vulkan</span>
            <span class="chip chip-hero">${effProfile}</span>
            <span class="chip chip-hero">${fpsLabel}</span>
          </div>
          <div class="hero-actions">
            <button class="btn btn-play" id="btn-play" type="button" ${isActive ? "disabled" : ""}>
              <svg class="icon" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
              Play
            </button>
            <button class="btn btn-glass" id="btn-hero-prepare" type="button" ${isActive ? "disabled" : ""}>Prepare</button>
            <button class="btn btn-glass" id="btn-hero-folder" type="button">Open folder</button>
            ${isActive ? `<button class="btn btn-danger" data-action="stop" type="button">Stop</button>` : ""}
          </div>
          <div class="hero-hints">
            <span class="hint-pair"><kbd class="kbd">F10</kbd> Live overlay</span>
            <span class="hint-pair"><kbd class="kbd">F9</kbd> Diagnostic frame</span>
          </div>
        </div>
      </div>
    </section>
  `;

  const cards = entries
    .map((e) => {
      const sel = e.title_id === entry.title_id;
      const thumb = state.artUrls.get(`${e.title_id}:cover`) || "";
      if (!state.artUrls.has(`${e.title_id}:cover`)) ensureArt(e.title_id, "cover");
      return `
        <button class="game-card ${sel ? "selected" : ""}" data-select-title="${esc(e.title_id)}" type="button">
          ${
            thumb
              ? `<img class="card-thumb" src="${thumb}" alt="">`
              : `<div class="card-thumb-fallback">${esc(e.display_name.slice(0, 2).toUpperCase())}</div>`
          }
          <div class="card-info">
            <div class="card-title">${esc(e.display_name)}</div>
            <div class="card-sub">${esc(e.title_id)}${e.version ? ` · v${esc(e.version)}` : ""}</div>
          </div>
          <span class="status-dot" style="background:${e.executable ? "var(--ok)" : "var(--warn)"}"></span>
        </button>`;
    })
    .join("");

  return `${header}${hero}
    <p class="section-label">All games</p>
    <div class="game-grid">${cards}</div>
    ${state.config?.library_root ? `<div class="footer-path">Library folder: ${esc(state.config.library_root)}</div>` : ""}
  `;
}

function renderPreparation() {
  const entry = selectedEntry();
  const active = state.launchStatus.active;
  const cacheDir = state.resolvedCacheDir || "~/.cache/boxon";
  const showWarm = state.warmProgress.active || state.warmProgress.finished_ok !== null;

  return `
    <div class="page-header">
      <div>
        <h1 class="page-title">Game preparation</h1>
        <p class="page-subtitle">Pre-build graphics shaders and GPU pipelines once so games start faster and run smoothly.</p>
      </div>
    </div>

    <div class="panel">
      <div class="form-row" style="justify-content:space-between;margin-bottom:14px;">
        <div>
          <div class="form-label">Shader cache folder</div>
          <div class="mono" style="font-size:12.5px;margin-top:2px;">${esc(cacheDir)}</div>
        </div>
        <button class="btn" id="btn-open-cache" type="button">Open folder</button>
      </div>

      ${
        entry
          ? `<div style="margin-bottom:14px;">
              <div style="font-weight:700;font-size:15px;">${esc(entry.display_name)} <span class="mono muted" style="font-size:12px;">(${esc(entry.title_id)})</span></div>
              <div class="mono muted" style="font-size:12px;margin-top:2px;">Scan target: ${esc(entry.root_dir)}</div>
            </div>
            <button class="btn btn-play" id="btn-warm-now" type="button" ${active ? "disabled" : ""}>
              Prepare shaders &amp; pipelines
            </button>`
          : `<p class="muted">Select a game in Library first.</p>`
      }

      <div id="prep-warm-slot">${showWarm ? buildWarmCardHtml() : ""}</div>
    </div>

    <div class="panel">
      <h2 class="panel-title">Cache maintenance</h2>
      ${
        !state.confirmClearCache
          ? `<button class="btn" id="btn-clear-ask" type="button">Clear cached shaders</button>`
          : `<div class="form-row">
              <span>Remove cached shader files inside <span class="mono">${esc(cacheDir)}</span>?</span>
              <button class="btn btn-danger" id="btn-clear-confirm" type="button">Confirm</button>
              <button class="btn" id="btn-clear-cancel" type="button">Cancel</button>
            </div>`
      }
    </div>
  `;
}

function renderProfiles() {
  const doc = state.profile.doc;
  const cfg = state.config;
  const resModes = ["1280x720", "1664x936", "1920x1080", "2560x1440", "3840x2160"];
  const launchMode = cfg.launch_mode || "normal";
  const isPw = launchMode === "portwatch_rt_on" || launchMode === "portwatch_rt_off";
  const isDiag = launchMode === "diagnostic";
  const lockBadge = (tag) => `<span class="lock-pill">${esc(tag)}</span>`;
  const hasFfxProfile = !!(state.profile?.doc && state.profile.doc.schema_version);
  const rawUpscaler = cfg.upscaler || "auto";
  const minScale = rawUpscaler === "fsr" && hasFfxProfile ? 0.67 : 0.50;
  const effScale = isPw ? 0.67 : Math.min(1.0, Math.max(minScale, Number(cfg.render_scale ?? 0.67)));
  // Present-path upscalers only run when the internal render is smaller than the output.
  const presentScalerIdle = !isPw && !(cfg.render_scale_auto ?? false) && effScale >= 1.0;
  const upscaler = (() => {
    const v = rawUpscaler;
    if (v === "fsr") return hasFfxProfile ? "fsr" : "auto";
    if ((v === "spatial" || v === "bilinear") && !presentScalerIdle) return v;
    return "auto";
  })();
  const logDir = state.liveLogDir || "$XDG_RUNTIME_DIR/boxon";
  const curTitle = selectedEntry();
  const titleOv = state.titleOverride || { fps_limit: null, render_scale: null };
  const shownHud = isDiag
    ? "detailed"
    : isPw
      ? (cfg.mini_hud === "detailed" ? "detailed" : "compact")
      : cfg.mini_hud;
  const shownShaderBanner = isDiag ? true : cfg.shader_overlay;
  const shownDiagLog = isDiag ? true : cfg.diagnostic_log;
  const shownWindow = isPw ? "fullscreen" : (cfg.window_mode || "borderless");
  const shownRes = isPw ? "3840x2160" : cfg.output_resolution;
  const shownAniso = isPw ? "off" : cfg.aniso;
  const shownSharpen = isPw ? 0 : Number(cfg.sharpen ?? 0);
  // #216: the present scaling filter (`overlay.conf` `present_filter`); PortWatch and the Series
  // profiles lock the console's linear-light scaling.
  const shownPresentFilter = isPw ? "scale" : (cfg.present_filter === "blit" ? "blit" : "scale");
  const shownGamescope = isPw ? true : cfg.use_gamescope;
  const shownMipDrop = isPw ? 0 : Number(cfg.mip_drop ?? 0);
  const shownBudgetMb = isPw ? 0 : Number(cfg.streaming_budget_mb ?? 0);
  const shownShadowScale = isPw ? "native" : (cfg.shadow_scale || "native");
  const shownRtEnabled = launchMode === "portwatch_rt_on"
    ? true
    : launchMode === "portwatch_rt_off"
      ? false
      : (cfg.rt_enabled ?? true);
  const vrsUnsupported = activeGpuLacksVrs();
  // Series profiles and PortWatch run the console's own shading: VRS `native`, `off` is a Custom choice.
  const shownVrs = isPw || vrsUnsupported ? "native" : (cfg.vrs_mode || "native");
  const shownQuadFades = cfg.quad_sample_fades ?? true;
  const shownTriggerHaptics = cfg.trigger_haptics || "medium";
  const shownLightbar = cfg.controller_lightbar || "dynamic";
  // #217: PortWatch measures SDR only; without an HDR10 display, Auto and HDR10 both fall back to SDR.
  const hdr10Unsupported = displayLacksHdr10(shownGamescope);
  const cfgHdr = ["hdr10", "sdr"].includes(cfg.hdr_mode) ? cfg.hdr_mode : "auto";
  const shownHdr = isPw ? "sdr" : hdr10Unsupported && cfgHdr === "hdr10" ? "auto" : cfgHdr;
  const hdrNitsIdle = isPw || shownHdr === "sdr" || hdr10Unsupported;
  const shownHdrPeak = Math.min(2000, Math.max(400, Math.round(Number(cfg.hdr_peak_nits ?? 1000) / 100) * 100));
  // PortWatch runs the console's convolution reverb (#219); Bypass is a Custom choice.
  const shownXdsp = isPw ? true : (cfg.xdsp_reverb ?? true);
  const shownFpsNative = isPw ? false : Boolean(cfg.fps_title_native ?? false);
  const shownFps = isPw ? 0 : Number(cfg.fps_limit ?? 60);
  const modeLock = isPw ? lockBadge("PortWatch") : isDiag ? lockBadge("Diagnostic") : "";
  const pwLock = isPw ? lockBadge("PortWatch") : "";
  const diagLock = isDiag ? lockBadge("Diagnostic") : "";
  const shownConsole = isPw ? "series-x" : (cfg.console_profile || "series-s");
  if (!state.overlayProfileMode) {
    state.overlayProfileMode = inferOverlayProfileMode(cfg);
  }
  const profileMode = isPw ? "series-x" : state.overlayProfileMode;
  return `
    <div class="page-header">
      <div>
        <h1 class="page-title">Overlay &amp; profiles</h1>
        <p class="page-subtitle">Profile mode, graphics scaling, display options, and per-game schemas.</p>
      </div>
    </div>

    <div class="panel">
      <h2 class="panel-title">Profile &amp; display settings</h2>
      <div class="form-grid">
        <div class="form-label">Profile mode ${pwLock} ${hintTip("Series S and Series X apply locked verified profiles immediately. Choose Custom to tune Base Target, Render Scale, Ray Tracing, Shadow Scale, Mip Drop, Streaming Budget, FPS Limit, Display Mode, and Present options.")}</div>
        <div class="segmented">
          ${[
            ["series-s", "Series S"],
            ["series-x", "Series X"],
            ["custom", "Custom"],
          ]
            .map(([val, lbl]) => `<button class="seg-btn ${profileMode === val ? "active" : ""}" data-ov-profile-mode="${val}" type="button" ${isPw ? "disabled" : ""}>${lbl}</button>`)
            .join("")}
        </div>

        <div class="form-label">Launch mode ${hintTip("Normal: uses your configured settings. Diagnostic: forces Detailed HUD, live log, markers, GPU queue stats, and frame capture hooks. PortWatch: locks Series X, 3840x2160 @ 67%, Gamescope 4K scaling, Detailed HUD, and PresentMon CSV logging.")}</div>
        <div class="segmented">
          ${[
            ["normal", "Normal"],
            ["diagnostic", "Diagnostic"],
            ["portwatch_rt_on", "PortWatch (RT On)"],
            ["portwatch_rt_off", "PortWatch (RT Off)"],
          ]
            .map(([val, lbl]) => `<button class="seg-btn ${launchMode === val ? "active" : ""}" data-ov-mode="${val}" type="button">${lbl}</button>`)
            .join("")}
        </div>

        <div class="form-label">Shader compile banner ${diagLock} ${hintTip("Displays a corner notice whenever Vulkan pauses to compile new shaders or pipelines.")}</div>
        <label class="form-row" style="cursor:${isDiag ? "not-allowed" : "pointer"};">
          <input id="chk-shader-overlay" type="checkbox" ${shownShaderBanner ? "checked" : ""} ${isDiag ? "disabled" : ""}>
          <span>Show "Compiling shaders N/M" banner during pipeline waits</span>
        </label>

        <div class="form-label">Live diagnostic log ${diagLock} ${hintTip(`Writes detailed vkback Vulkan telemetry to ${logDir}/vk.log for debugging stutters or crashes.`)}</div>
        <div class="form-row">
          <label class="form-row" style="cursor:${isDiag ? "not-allowed" : "pointer"};">
            <input id="chk-diag-log" type="checkbox" ${shownDiagLog ? "checked" : ""} ${isDiag ? "disabled" : ""}>
            <span>Write vkback telemetry (<span class="mono">VKB_LIVE_LOG</span>)</span>
          </label>
          <button class="btn" id="btn-open-diag-log" type="button">Open log folder</button>
        </div>

        <div class="form-label">Stream capture ${pwLock} ${hintTip("Launches the game inside a Gamescope virtual display so OBS and screen recorders capture cleanly.")}</div>
        <label class="form-row" style="cursor:${isPw ? "not-allowed" : "pointer"};">
          <input id="chk-gamescope" type="checkbox" ${shownGamescope ? "checked" : ""} ${isPw ? "disabled" : ""}>
          <span>Wrap launch in Gamescope virtual display (for OBS / streaming)</span>
        </label>
      </div>

      ${
        profileMode !== "custom"
          ? `<div class="warm-card" style="margin-top:16px;">
               <div style="font-weight:700;">${profileMode === "series-s" ? "Series S (Locked Profile)" : "Series X (Locked Profile)"}</div>
               <div class="muted" style="font-size:12.5px;margin-top:4px;">
                 ${
                   profileMode === "series-s"
                     ? "1920x1080 Base Target · Render Scale 0.67× · Ray Tracing On · LOD Dither Fades On · Medium Trigger Haptics · Dynamic Lightbar · 60 FPS · Mailbox Present · Linear-Light Present Scaling + UI Composite · HDR10 Auto (1000 nits) · Native Shadows · Mip Drop 0 · Auto Pool Budget"
                     : "3840x2160 Base Target · Render Scale 0.67× · Ray Tracing On · LOD Dither Fades On · Medium Trigger Haptics · Dynamic Lightbar · 60 FPS · Mailbox Present · Linear-Light Present Scaling + UI Composite · HDR10 Auto (1000 nits) · Native Shadows · Mip Drop 0 · Auto Pool Budget"
                 }
               </div>
             </div>`
          : `<div class="form-grid" style="margin-top:16px;padding-top:16px;border-top:1px solid var(--border);">
               <div class="form-label">Base target ${hintTip("Hardware target reported to the game: Series S (1920x1080) or Series X (3840x2160).")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownConsole === "series-s" ? "active" : ""}" data-ov-console="series-s" type="button">Series S (1920x1080)</button>
                 <button class="seg-btn ${shownConsole !== "series-s" ? "active" : ""}" data-ov-console="series-x" type="button">Series X (3840x2160)</button>
               </div>

               <div class="form-label">Render scale ${hintTip("Internal render scale (0.50–1.00; 0.67–1.00 when Engine FSR is selected), wired automatically via runtime own_scale discovery.")}</div>
               <div class="range-wrap">
                 <input id="inp-ov-scale-global" type="range" min="${minScale.toFixed(2)}" max="1.0" step="0.01" value="${effScale.toFixed(2)}">
                 <span id="lbl-ov-scale-global" class="mono">${Math.round(effScale * 100)}% (${effScale.toFixed(2)}x)</span>
               </div>

               <div class="form-label">Upscaler ${hasFfxProfile ? "" : lockBadge("FSR: no profile picker")} ${presentScalerIdle ? lockBadge("Present scalers: render scale 100%") : ""} ${hintTip("Game default leaves scaling to the title. Engine FidelityFX (FSR) requires a loaded title profile with picker/ffx_scale support. Present spatial (Catmull-Rom + RCAS) and Present bilinear (VKB_UPSCALER) only apply when render scale is below 100%, because the present scaler only runs when enlarging the image.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${upscaler === "auto" ? "active" : ""}" data-ov-upscaler="auto" type="button">Game default</button>
                 <button class="seg-btn ${upscaler === "fsr" ? "active" : ""}" data-ov-upscaler="fsr" type="button" ${hasFfxProfile ? "" : "disabled"}>Engine FidelityFX (FSR)</button>
                 <button class="seg-btn ${upscaler === "spatial" ? "active" : ""}" data-ov-upscaler="spatial" type="button" ${presentScalerIdle ? "disabled" : ""} title="${presentScalerIdle ? "Only applies when render scale < 100%" : "Catmull-Rom + RCAS spatial upscale at present"}">Present spatial (Catmull-Rom + RCAS)</button>
                 <button class="seg-btn ${upscaler === "bilinear" ? "active" : ""}" data-ov-upscaler="bilinear" type="button" ${presentScalerIdle ? "disabled" : ""} title="${presentScalerIdle ? "Only applies when render scale < 100%" : "Hardware bilinear blit at present"}">Present bilinear</button>
               </div>

               <div class="form-label">Ray tracing ${hintTip("Hardware ray-query acceleration (RTGI & reflections). Turning Off forces zero-ray fallback (BOXON_RT=0), which removes indirect lighting and glass reflections in titles without a raster GI fallback.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownRtEnabled ? "active" : ""}" data-ov-rt="on" type="button">On (Native)</button>
                 <button class="seg-btn ${!shownRtEnabled ? "active" : ""}" data-ov-rt="off" type="button">Off</button>
               </div>

               <div class="form-label">Variable Rate Shading (VRS) ${pwLock} ${vrsUnsupported ? lockBadge("Unsupported by GPU") : ""} ${hintTip("Native (Console) applies the title's own D3D12 shading rates through VK_KHR_fragment_shading_rate. Off forces full-rate 1x1 shading (VKB_VRS_MODE=off). Series S, Series X and PortWatch lock Native. Takes effect live from F10, Renderer.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownVrs === "native" ? "active" : ""}" data-ov-vrs="native" type="button" ${vrsUnsupported || isPw ? "disabled" : ""}>Native (Console)</button>
                 <button class="seg-btn ${shownVrs === "off" ? "active" : ""}" data-ov-vrs="off" type="button" ${vrsUnsupported || isPw ? "disabled" : ""}>Off (Force 1x1 Full Rate)</button>
               </div>

               <div class="form-label">LOD Dither Fades (Quad Mask) ${hintTip("The console's 2x2 pixel-quad sample masks (OMSetSampleMaskX) that cross-dissolve foliage, props and character/vehicle LOD swaps. On is console native and what the Series S / Series X profiles lock; Off draws every pixel of every fade (the pre-fix look).")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownQuadFades ? "active" : ""}" data-ov-quad="on" type="button">On (Console Native)</button>
                 <button class="seg-btn ${!shownQuadFades ? "active" : ""}" data-ov-quad="off" type="button">Off</button>
               </div>

               <div class="form-label">Trigger haptics ${hintTip("How hard a DualSense's adaptive triggers push back where the title sends trigger force (BOXON_DS_TRIGGER_STRENGTH). Medium is the console default and what the Series S / Series X profiles lock. Xbox One / Series / Elite impulse trigger motors play the same trigger levels at this strength on native Windows (Windows.Gaming.Input); under Wine / Proton they stay off, since Wine has no Windows.Gaming.Input. Off leaves both triggers free and folds the trigger cues into the grip rumble (and the high-frequency motor on other pads).")}</div>
               <div class="segmented">
                 ${[
                   ["strong", "Strong"],
                   ["medium", "Medium (Console)"],
                   ["weak", "Weak"],
                   ["off", "Off (Fold into Rumble)"],
                 ]
                   .map(([val, lbl]) => `<button class="seg-btn ${shownTriggerHaptics === val ? "active" : ""}" data-ov-trigger-haptics="${val}" type="button">${lbl}</button>`)
                   .join("")}
               </div>

               <div class="form-label">Controller lightbar ${hintTip("DualSense and DualShock 4 lightbar color (BOXON_DS_LIGHTBAR). Dynamic is the runtime's own blue and what the Series S / Series X profiles lock; Off turns it dark; the others hold one color.")}</div>
               <div class="segmented">
                 ${[
                   ["dynamic", "Dynamic"],
                   ["off", "Off"],
                   ["blue", "Blue"],
                   ["red", "Red"],
                   ["green", "Green"],
                   ["white", "White"],
                   ["purple", "Purple"],
                 ]
                   .map(([val, lbl]) => `<button class="seg-btn ${shownLightbar === val ? "active" : ""}" data-ov-lightbar="${val}" type="button">${lbl}</button>`)
                   .join("")}
               </div>

               <div class="form-label">Hardware Convolution Reverb (XDsp) ${pwLock} ${hintTip("The console's audio DSP convolution reverb: the wet returns of rooms, interiors and tunnels, computed on the CPU block by block (BOXON_XDSP). On is console native and what the Series S / Series X profiles lock; Bypass (Dry) outputs silent reverb returns to A/B the acoustics or shed DSP load on low-core-count CPUs. Applies at launch.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownXdsp ? "active" : ""}" data-ov-xdsp="on" type="button" ${isPw ? "disabled" : ""}>On (Console Native)</button>
                 <button class="seg-btn ${!shownXdsp ? "active" : ""}" data-ov-xdsp="bypass" type="button" ${isPw ? "disabled" : ""}>Bypass (Dry)</button>
               </div>

               <div class="form-label">Shadow / probe scale ${hintTip("Scales shadow and lighting probe cost on lower-tier GPUs.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownShadowScale === "native" ? "active" : ""}" data-ov-shadow="native" type="button">Native (100%)</button>
                 <button class="seg-btn ${shownShadowScale === "half" ? "active" : ""}" data-ov-shadow="half" type="button">Half (50%)</button>
               </div>

               <div class="form-label">Texture mip drop ${hintTip("Drop highest texture mips on VRAM-constrained GPUs (0 = Native, 1 = Half, 2 = Quarter).")}</div>
               <div class="segmented">
                 ${[
                   [0, "0 (Native)"],
                   [1, "1 (Half)"],
                   [2, "2 (Quarter)"],
                 ]
                   .map(([val, lbl]) => `<button class="seg-btn ${shownMipDrop === val ? "active" : ""}" data-ov-mip-drop="${val}" type="button">${lbl}</button>`)
                   .join("")}
               </div>

               <div class="form-label">Streaming pool budget ${hintTip("Soft VRAM budget ceiling for texture residency and eviction. Auto sizes the pool from your card's VRAM, read at launch; a fixed value overrides it.")}</div>
               <div class="segmented">
                 ${[
                   [0, "Auto"],
                   [512, "512 MB"],
                   [1024, "1024 MB"],
                   [2048, "2048 MB"],
                 ]
                   .map(([mb, lbl]) => `<button class="seg-btn ${shownBudgetMb === mb ? "active" : ""}" data-ov-budget="${mb}" type="button">${lbl}</button>`)
                   .join("")}
               </div>

               <div class="form-label">Streaming detile budget ${hintTip("Max MB of streamed Xbox textures converted per frame.")}</div>
               <div class="segmented">
                 ${[32, 64, 128, 256]
                   .map((mb) => `<button class="seg-btn ${Number(cfg.refresh_mb) === mb ? "active" : ""}" data-ov-refresh="${mb}" type="button">${mb} MB</button>`)
                   .join("")}
               </div>

               <div class="form-label">FPS limit / frame pacing ${hintTip("Controls both the guest D3D12.X SetFrameIntervalX frame-token clock and the host Vulkan presenter pacer. Uncapped (0) removes all guest and host frame-interval sleeps; Title Native leaves SetFrameIntervalX under title control.")}</div>
               <div class="form-row" style="flex-wrap:wrap;gap:8px;">
                 <div class="segmented">
                   ${[
                     ["0", "Uncapped (0)"],
                     ["30", "30"],
                     ["45", "45"],
                     ["60", "60"],
                     ["120", "120"],
                     ["native", "Title Native"],
                   ]
                     .map(([val, lbl]) => {
                       const active = val === "native" ? shownFpsNative : (!shownFpsNative && shownFps === Number(val));
                       return `<button class="seg-btn ${active ? "active" : ""}" data-ov-fps-preset="${val}" type="button">${lbl}</button>`;
                     })
                     .join("")}
                 </div>
                 <input class="input" id="inp-ov-fps-limit" type="number" min="0" max="240" value="${shownFps}" style="width:96px" ${shownFpsNative ? "disabled" : ""} title="Custom FPS cap (0 = uncapped, 1–240 Hz)">
               </div>

               <div class="form-label">Display mode ${hintTip("Fullscreen or Borderless fills your physical monitor; Windowed sizes a centered floating window to Window Size.")}</div>
               <div class="segmented">
                 ${[
                   ["fullscreen", "Fullscreen"],
                   ["borderless", "Borderless"],
                   ["windowed", "Windowed"],
                 ]
                   .map(([val, lbl]) => `<button class="seg-btn ${shownWindow === val ? "active" : ""}" data-ov-window="${val}" type="button">${lbl}</button>`)
                   .join("")}
               </div>

               <div class="form-label">Output resolution ${pwLock} ${hintTip("Output dimensions exported to BOXON_OUTPUT, BOXON_DISPLAY_MODE, Gamescope (-W/-H), and Windowed CreateWindowEx.")}</div>
               <select class="select" id="sel-output-res" style="width:180px;" ${isPw ? "disabled" : ""}>
                 ${resModes.map((m) => `<option value="${m}" ${shownRes === m ? "selected" : ""}>${m}</option>`).join("")}
               </select>

               <div class="form-label">Present mode ${hintTip("Immediate: lowest latency, may tear. Mailbox: low latency without tearing. Fifo (VSync): locked to monitor refresh.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${cfg.present_mode === "immediate" ? "active" : ""}" data-ov-present="immediate" type="button">Immediate</button>
                 <button class="seg-btn ${cfg.present_mode === "mailbox" ? "active" : ""}" data-ov-present="mailbox" type="button">Mailbox</button>
                 <button class="seg-btn ${cfg.present_mode === "fifo" ? "active" : ""}" data-ov-present="fifo" type="button">Fifo (VSync)</button>
               </div>

               <div class="form-label">Anisotropic filtering</div>
               <div class="segmented">
                 ${["off", "4x", "8x", "16x"]
                   .map((a) => `<button class="seg-btn ${shownAniso === a ? "active" : ""}" data-ov-aniso="${a}" type="button">${a === "off" ? "Off" : a.toUpperCase()}</button>`)
                   .join("")}
               </div>

               <div class="form-label">Present scaling filter ${pwLock} ${hintTip("How the game frame is resampled into the window, in linear light, with the 4K UI plane composited over it in linear light either way. Linear Area / Catmull-Rom is console-authentic (what Series S / Series X lock); Bilinear Blit uses one bilinear tap. Takes effect live from F10, Renderer.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownPresentFilter === "scale" ? "active" : ""}" data-ov-present-filter="scale" type="button" ${isPw ? "disabled" : ""}>Linear Area / Catmull-Rom</button>
                 <button class="seg-btn ${shownPresentFilter === "blit" ? "active" : ""}" data-ov-present-filter="blit" type="button" ${isPw ? "disabled" : ""}>Bilinear Blit</button>
               </div>

               <div class="form-label">Dynamic Range (HDR10) ${pwLock} ${hdr10Unsupported ? lockBadge("HDR10 unsupported by display/compositor") : ""} ${hintTip("Auto tells the title HDR10 is on when the display offers an HDR10 (ST.2084 PQ, BT.2020) surface and presents PQ; otherwise SDR. HDR10 also presents an SDR title as PQ with SDR white at 203 nits (the ITU-R BT.2408 reference white; fixed). Force SDR never touches the display's HDR mode. Series S / Series X lock Auto; PortWatch locks SDR. Applies at the next launch (BOXON_HDR).")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownHdr === "auto" ? "active" : ""}" data-ov-hdr="auto" type="button" ${isPw ? "disabled" : ""}>Auto</button>
                 <button class="seg-btn ${shownHdr === "hdr10" ? "active" : ""}" data-ov-hdr="hdr10" type="button" ${isPw || hdr10Unsupported ? "disabled" : ""}>HDR10 (ST.2084 PQ)</button>
                 <button class="seg-btn ${shownHdr === "sdr" ? "active" : ""}" data-ov-hdr="sdr" type="button" ${isPw ? "disabled" : ""}>Force SDR</button>
               </div>

               <div class="form-label">HDR Peak Brightness (nits) ${hdrNitsIdle ? lockBadge("HDR10 only") : ""} ${hintTip("The display peak reported to the title (XDisplayTryEnableHdrMode max tone-map luminance) and in the HDR10 mastering metadata (BOXON_HDR_NITS); titles calibrate their own in-game brightness from it. SDR white is fixed at 203 nits.")}</div>
               <div class="range-wrap">
                 <input id="inp-hdr-peak" type="range" min="400" max="2000" step="100" value="${shownHdrPeak}" ${hdrNitsIdle ? "disabled" : ""}>
                 <span id="lbl-hdr-peak" class="mono">${shownHdrPeak} nits</span>
               </div>

               <div class="form-label">RCAS present sharpening ${hintTip("Sharpens the game scene (plane 0) only, in linear light, before the UI plane is composited: HUD and subtitles are never sharpened. 0 = Off.")}</div>
               <div class="range-wrap">
                 <input id="inp-sharpen" type="range" min="0" max="1" step="0.1" value="${shownSharpen}">
                 <span id="lbl-sharpen" class="mono">${shownSharpen <= 0.05 ? "Off" : shownSharpen.toFixed(1)}</span>
               </div>

               <div class="form-label">Corner Mini-HUD ${modeLock} ${hintTip("Shows live FPS, frame time, and VRAM usage on top of the game. Toggle in-game anytime with F10.")}</div>
               <div class="segmented">
                 <button class="seg-btn ${shownHud === "off" ? "active" : ""}" data-ov-hud="off" type="button" ${isDiag ? "disabled" : ""}>Off</button>
                 <button class="seg-btn ${shownHud === "compact" ? "active" : ""}" data-ov-hud="compact" type="button" ${isDiag ? "disabled" : ""}>Compact</button>
                 <button class="seg-btn ${shownHud === "detailed" ? "active" : ""}" data-ov-hud="detailed" type="button" ${isDiag ? "disabled" : ""}>Detailed</button>
               </div>
             </div>`
      }

      <div class="form-row" style="margin-top:18px;">
        <button class="btn btn-primary" id="btn-save-overlay" type="button">Apply overlay settings</button>
        ${profileMode === "custom" ? `<button class="btn" id="btn-auto-tune" type="button" ${isPw ? "disabled" : ""}>Auto-tune from hardware</button>` : ""}
        <button class="btn" id="btn-toggle-logs-inline" type="button">${state.logDrawerOpen ? "Hide session log" : "View session log"}</button>
      </div>
      ${
        launchMode === "diagnostic"
          ? `<div class="warm-card" style="margin-top:14px;">
              <div style="font-weight:700;margin-bottom:6px;">Diagnostic capture active on next launch</div>
              <div class="muted" style="font-size:12.5px;margin-bottom:10px;">
                Enables <span class="mono">VKB_LIVE_LOG</span> (<span class="mono">${esc(logDir)}/vk.log</span>), <span class="mono">VKB_STATS=1</span>, <span class="mono">VKB_MARKS=1</span>, <span class="mono">VKB_LIVE_SHOT=${esc(logDir)}/shot</span>, shader compile banner, and Detailed Corner Mini-HUD.
              </div>
              <div class="form-row">
                <button class="btn" id="btn-diag-capture" type="button">Capture frame trace</button>
                <button class="btn" id="btn-open-diag-callout" type="button">Open ${esc(logDir)}</button>
              </div>
            </div>`
          : ""
      }
      ${
        launchMode === "portwatch_rt_on" || launchMode === "portwatch_rt_off"
          ? `<div class="warm-card" style="margin-top:14px;">
              <div style="font-weight:700;margin-bottom:6px;">PortWatch Lab Benchmark Compliance (${launchMode === "portwatch_rt_on" ? "RT On" : "RT Off"})</div>
              <div class="muted" style="font-size:12.5px;line-height:1.5;">
                Series X · 3840×2160 output · 67% (1440p) internal · No Frame Gen · Aniso Off · ${shownHud === "detailed" ? "Detailed" : "Compact"} HUD · CSV: <span class="mono">${esc(logDir)}/portwatch-frametimes.csv</span>${shownDiagLog ? "" : " · Enable Live diagnostic log for frame traces"} · <span class="mono">Super+S</span> in Gamescope for 4K #evidence
              </div>
              <div class="form-row" style="margin-top:10px;">
                <button class="btn" id="btn-diag-capture" type="button">Capture frame trace</button>
                <button class="btn" id="btn-open-diag-callout" type="button">Open ${esc(logDir)}</button>
              </div>
            </div>`
          : ""
      }
      ${
        state.autoTuneReport
          ? `<div class="warm-card" style="margin-top:14px;">
              <div style="font-weight:700;margin-bottom:6px;">Detected hardware &amp; applied preset</div>
              <div class="muted" style="font-size:12.5px;margin-bottom:8px;">
                ${esc(state.autoTuneReport.profile.gpu_name)}${state.autoTuneReport.profile.vram_mb ? ` (${Math.round(state.autoTuneReport.profile.vram_mb / 1024)} GB VRAM)` : ""}
                · ${esc(state.autoTuneReport.profile.cpu_threads)} CPU threads${state.autoTuneReport.profile.ram_mb ? ` · ${Math.round(state.autoTuneReport.profile.ram_mb / 1024)} GB RAM` : ""}
                · ${esc(state.autoTuneReport.profile.display_width)}x${esc(state.autoTuneReport.profile.display_height)}@${esc(state.autoTuneReport.profile.display_hz)}Hz${state.autoTuneReport.profile.vrr_capable ? " (VRR)" : ""}
                · Gamescope: ${state.autoTuneReport.profile.gamescope_available ? "installed" : "missing"}
              </div>
              <ul style="margin:0;padding-left:18px;font-size:12.5px;line-height:1.5;color:var(--ink-muted);">
                ${state.autoTuneReport.notes.map((n) => `<li>${esc(n)}</li>`).join("")}
              </ul>
            </div>`
          : ""
      }
    </div>

    <div class="panel" id="panel-title-overrides">
      <h2 class="panel-title">Per-game overrides</h2>
      ${
        curTitle
          ? `<div style="margin-bottom:12px;">
              <div style="font-weight:700;">${esc(curTitle.display_name)} <span class="mono muted" style="font-size:12px;">(${esc(curTitle.title_id)})</span></div>
              <div class="muted" style="font-size:12.5px;margin-top:2px;">Leave a field blank to inherit the global setting above.</div>
            </div>
            <div class="form-grid">
              <div class="form-label">FPS limit override ${hintTip("Optional per-title FPS cap (0 = uncapped, 1–240). Blank inherits global.")}</div>
              <input class="input" id="inp-title-ov-fps" type="text" value="${titleOv.fps_limit == null ? "" : esc(String(titleOv.fps_limit))}" placeholder="Inherit global (${esc(String(cfg.fps_limit ?? 60))})" style="width:180px;">
              <div class="form-label">Render scale override ${hintTip("Optional per-title internal render scale (0.50–1.00). Blank inherits global.")}</div>
              <input class="input" id="inp-title-ov-scale" type="text" value="${titleOv.render_scale == null ? "" : esc(Number(titleOv.render_scale).toFixed(2))}" placeholder="Inherit global (${effScale.toFixed(2)})" style="width:180px;">
            </div>
            <div class="form-row" style="margin-top:14px;">
              <button class="btn btn-primary" id="btn-title-ov-save" type="button">Save per-game overrides</button>
              <button class="btn" id="btn-title-ov-reset" type="button">Reset to global</button>
            </div>`
          : `<p class="muted">Select a game in Library to configure per-game overrides.</p>`
      }
    </div>

    <div class="panel">
      <h2 class="panel-title">Per-game schema profile</h2>
      <div class="form-row">
        <span class="form-label">Profile file</span>
        <input class="input grow" id="inp-profile-path" type="text" value="${esc(state.profile.path)}">
        <button class="btn" id="btn-profile-browse" type="button">Browse...</button>
        <button class="btn" id="btn-profile-load" type="button">Load</button>
        <button class="btn btn-primary" id="btn-profile-save" type="button" ${doc ? "" : "disabled"}>Save</button>
      </div>
      ${state.profile.feedback ? `<p class="muted" style="margin:10px 0 0;color:var(--signal);">${esc(state.profile.feedback)}</p>` : ""}
      ${
        doc
          ? `<hr style="border:none;border-top:1px solid var(--border);margin:16px 0;">
            <div style="font-weight:700;margin-bottom:12px;">Title ID: ${esc(doc.title_id)} · ${esc(doc.label)}</div>
            <div class="form-grid">
              <div class="form-label">Default FPS target</div>
              <input class="input" id="inp-profile-fps" type="number" min="0" max="240" value="${esc(doc.default_fps)}">
              ${(doc.fields || [])
                .map(
                  (f, i) => `
                  <div class="form-label">${esc(f.label)}</div>
                  <input class="input profile-field" data-idx="${i}" type="text" value="${esc(f.value)}">`
                )
                .join("")}
            </div>`
          : ""
      }
    </div>
  `;
}

function renderSaves() {
  const s = state.saves;
  const rows = (s.containers || [])
    .map(
      (c) => `
      <div class="list-row">
        <div>
          <strong>${esc(c.name)}</strong>
          <span class="muted"> · v${c.version} · ${(c.blobs || []).length} file(s)</span>
        </div>
        <button class="btn export-save-btn" data-save-name="${esc(c.name)}" type="button">Export</button>
      </div>`
    )
    .join("");

  return `
    <div class="page-header">
      <div>
        <h1 class="page-title">Saves &amp; backups</h1>
        <p class="page-subtitle">Back up, inspect, or import save slots stored by Boxon.</p>
      </div>
    </div>

    <div class="panel">
      <div class="form-grid">
        <div class="form-label">Saves folder</div>
        <div class="form-row">
          <input class="input grow" id="inp-save-root" type="text" value="${esc(s.root)}">
          <button class="btn" id="btn-save-root-browse" type="button">Browse...</button>
          <button class="btn" id="btn-save-root-open" type="button">Open folder</button>
          <button class="btn" id="btn-save-refresh" type="button">Refresh</button>
        </div>

        <div class="form-label">Backup / Export folder</div>
        <div class="form-row">
          <input class="input grow" id="inp-backup-dir" type="text" value="${esc(s.backupDir)}">
          <button class="btn" id="btn-backup-browse" type="button">Browse...</button>
          <button class="btn" id="btn-backup-open" type="button">Open folder</button>
          <button class="btn" id="btn-backup-all" type="button">Backup all</button>
        </div>

        <div class="form-label">Import save file</div>
        <div class="form-row">
          <input class="input grow" id="inp-import-src" type="text" value="${esc(s.importSrc)}">
          <button class="btn" id="btn-import-browse" type="button">Browse...</button>
          <input class="input" id="inp-import-slot" type="text" style="width:120px" value="${esc(s.importSlot)}" placeholder="slot_01">
          <button class="btn btn-primary" id="btn-import-run" type="button">Import</button>
        </div>
      </div>
      ${rows ? `<hr style="border:none;border-top:1px solid var(--border);margin:16px 0;">${rows}` : `<p class="muted" style="margin:14px 0 0;">Click Refresh to list save containers.</p>`}
    </div>
  `;
}

function renderSettings() {
  const cfg = state.config;
  const gpus = state.hardware.gpus || [];
  const showGpuPicker = gpus.length > 1 || !!cfg.gpu_selector;
  const isPw = cfg.launch_mode === "portwatch_rt_on" || cfg.launch_mode === "portwatch_rt_off";

  return `
    <div class="page-header">
      <div>
        <h1 class="page-title">Settings</h1>
        <p class="page-subtitle">Appearance, graphics card, folders, and diagnostic tools.</p>
      </div>
    </div>

    ${
      isPw
        ? `<div class="warm-card" style="margin-top:0;margin-bottom:16px;">
            <div style="font-weight:700;">PortWatch benchmark mode is active</div>
            <div class="muted" style="font-size:12.5px;margin-top:4px;">Graphics profile options are locked to Lab rules. Switch Launch mode back to Normal in Overlay &amp; Profiles to unlock.</div>
          </div>`
        : ""
    }

    <div class="panel">
      <div class="form-grid">
        <div class="form-label">Appearance</div>
        <div class="segmented">
          <button class="seg-btn ${cfg.dark_theme ? "active" : ""}" data-set-theme="dark" type="button">Pit wall (dark)</button>
          <button class="seg-btn ${!cfg.dark_theme ? "active" : ""}" data-set-theme="light" type="button">Daylight (light)</button>
        </div>

        ${
          showGpuPicker
            ? `<div class="form-label">Graphics card</div>
               <select class="select" id="sel-gpu">
                 <option value="" ${!cfg.gpu_selector ? "selected" : ""}>Automatic (Recommended)</option>
                 ${gpus
                   .map(
                     (g) =>
                       `<option value="${esc(g.selector)}" ${cfg.gpu_selector === g.selector ? "selected" : ""}>${esc(g.name)} (${esc(g.kind)})</option>`
                   )
                   .join("")}
               </select>`
            : ""
        }

        <div class="form-label">Saves folder</div>
        <div class="form-row">
          <input class="input grow" id="inp-data-dir" type="text" value="${esc(cfg.data_dir)}">
          <button class="btn" id="btn-data-browse" type="button">Browse...</button>
          <button class="btn" id="btn-data-open" type="button">Open folder</button>
        </div>

        <div class="form-label">Shader cache folder</div>
        <div class="form-row">
          <input class="input grow" id="inp-cache-dir" type="text" value="${esc(cfg.cache_dir)}" placeholder="Default (${esc(state.resolvedCacheDir)})">
          <button class="btn" id="btn-cache-browse" type="button">Browse...</button>
          <button class="btn" id="btn-cache-open" type="button">Open folder</button>
        </div>
      </div>

      <div style="margin-top:16px;">
        <label class="form-row" style="cursor:pointer;">
          <input id="chk-dev" type="checkbox" ${cfg.developer_mode ? "checked" : ""}>
          <span>Developer options</span>
        </label>
      </div>

      ${
        cfg.developer_mode
          ? `<div class="form-grid" style="margin-top:14px;">
              <div class="form-label">Raw GPU selector</div>
              <input class="input" id="inp-gpu-raw" type="text" value="${esc(cfg.gpu_selector)}">
              <div class="form-label">Boxon executable</div>
              <div class="form-row">
                <input class="input grow" id="inp-runtime-path" type="text" value="${esc(cfg.runtime_path)}" placeholder="Auto-detected">
                <button class="btn" id="btn-runtime-browse" type="button">Browse...</button>
              </div>
              <div class="form-label">Wine / Proton runner</div>
              <div class="form-row">
                <input class="input grow" id="inp-wine-path" type="text" value="${esc(cfg.wine_path)}" placeholder="Auto-detected">
                <button class="btn" id="btn-wine-browse" type="button">Browse...</button>
              </div>
              <div class="form-label">Telemetry endpoint ${hintTip("Optional HTTPS override URL for anonymized crash/session reports. Leave blank for the default endpoint.")}</div>
              <input class="input grow" id="inp-telemetry-endpoint" type="text" value="${esc(cfg.telemetry_endpoint || "")}" placeholder="https://boxon.dumawtf.com/v1/reports">
            </div>`
          : ""
      }

      <div class="form-row" style="margin-top:18px;">
        <button class="btn btn-primary" id="btn-save-settings" type="button">Save settings</button>
        <button class="btn" id="btn-copy-diag" type="button">Copy diagnostics</button>
        <button class="btn" id="btn-settings-report" type="button">Send report...</button>
      </div>
    </div>

    ${renderUpdatesPanel()}
    ${renderKeyboardPanel()}
    ${renderControllersPanel()}
  `;
}

function buildUpdateProgressHtml() {
  const u = state.updater;
  const prog = u.progress;
  if (!u.installing && !prog) return "";
  const progPct =
    prog && prog.total_bytes > 0
      ? Math.min(100, Math.round((prog.downloaded_bytes / prog.total_bytes) * 100))
      : null;
  return `
    <div style="margin-top:12px;">
      <div class="progress-track">
        <div class="progress-fill ${progPct === null ? "indeterminate" : ""}" style="width:${progPct ?? 38}%"></div>
      </div>
      <div class="warm-sub">
        <span>${esc(prog?.message || "Working...")}</span>
        <span class="mono">${prog && prog.total_bytes > 0 ? `${fmtBytes(prog.downloaded_bytes)} / ${fmtBytes(prog.total_bytes)}` : ""}</span>
      </div>
    </div>`;
}

function renderUpdateProgressOnly() {
  const slot = document.getElementById("update-progress-slot");
  if (slot) slot.innerHTML = buildUpdateProgressHtml();
}

function renderUpdatesPanel() {
  const cfg = state.config || {};
  const u = state.updater;
  const info = u.info;
  const installedVer = state.appVersion || info?.current_version || "";
  const busy = state.launchStatus.active;
  const prog = u.progress;

  let statusCard = `<p class="muted" style="margin:12px 0 0;font-size:12.5px;">Checks <span class="mono">api.github.com</span> for official releases and verifies <span class="mono">SHA256SUMS.txt</span> before replacing any files.</p>`;
  if (u.error) {
    statusCard = `<div class="report-crash-callout" style="margin:12px 0 0;">${esc(u.error)}</div>`;
  } else if (u.result) {
    statusCard = `
      <div class="warm-card" style="margin-top:12px;">
        <div style="font-weight:700;">${esc(u.result.message)}</div>
        <div class="form-row" style="margin-top:10px;">
          ${u.result.restart_required ? `<button class="btn btn-play" id="btn-update-relaunch" type="button">Restart Boxon</button>` : ""}
          ${u.result.downloaded_path ? `<button class="btn" id="btn-update-open-folder" type="button">Open Downloads folder</button>` : ""}
        </div>
      </div>`;
  } else if (info && info.update_available) {
    const installLbl = info.can_self_update ? `Download & Install ${info.tag_name}` : `Download package (${info.tag_name})`;
    statusCard = `
      <div class="warm-card" style="margin-top:12px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
          <div>
            <div style="font-weight:700;">Update available: ${esc(info.tag_name)}</div>
            <div class="muted" style="font-size:12px;margin-top:2px;">
              Installed: <span class="mono">v${esc(info.current_version)}</span> · Latest: <span class="mono">v${esc(info.latest_version)}</span>
              ${info.target_asset_name ? ` · Asset: <span class="mono">${esc(info.target_asset_name)}</span>` : ""}
            </div>
          </div>
          <div class="form-row">
            <button class="btn btn-play" id="btn-update-install" type="button" ${busy || u.installing ? "disabled" : ""}>${u.installing ? "Installing..." : esc(installLbl)}</button>
            <button class="btn" id="btn-update-skip" type="button" ${u.installing ? "disabled" : ""}>Skip version</button>
            ${info.release_url ? `<button class="btn" id="btn-update-release" type="button">Release notes</button>` : ""}
          </div>
        </div>
        ${busy ? `<div class="muted" style="font-size:12px;margin-top:8px;">Stop the running game or shader preparation before installing an update.</div>` : ""}
        ${
          info.release_notes
            ? `<details class="update-notes"><summary>View changelog</summary><pre class="report-preview">${esc(info.release_notes)}</pre></details>`
            : ""
        }
      </div>`;
  } else if (info) {
    statusCard = `<p class="muted" style="margin:12px 0 0;font-size:12.5px;">${
      info.skipped
        ? `Update ${esc(info.tag_name)} is currently skipped. Click "Check for updates" to inspect it anyway.`
        : `Up to date on v${esc(info.current_version)} (latest release ${esc(info.tag_name)}).`
    }</p>`;
  }

  return `
    <div class="panel">
      <div class="page-header" style="margin-bottom:10px;">
        <div>
          <h2 class="panel-title" style="margin:0;">Updates</h2>
          <p class="muted" style="margin:4px 0 0;font-size:12.5px;">
            Current version: <span class="mono">v${esc(installedVer || "0.13.0")}</span>
            ${info?.install_label ? ` · Install mode: ${esc(info.install_label)}` : ""}
          </p>
        </div>
        <div class="header-actions">
          <button class="btn" id="btn-update-check" type="button" ${u.checking || u.installing ? "disabled" : ""}>
            ${u.checking ? "Checking..." : "Check for updates"}
          </button>
        </div>
      </div>

      <label class="form-row" style="cursor:pointer;">
        <input id="chk-auto-updates" type="checkbox" ${cfg.auto_check_updates !== false ? "checked" : ""}>
        <span>Check GitHub Releases automatically on startup</span>
      </label>

      ${
        cfg.skipped_update_version
          ? `<div class="form-row" style="margin-top:8px;">
               <span class="muted" style="font-size:12px;">Skipped release: <span class="mono">${esc(cfg.skipped_update_version)}</span></span>
               <button class="link-btn" id="btn-update-clear-skip" type="button">Clear skip</button>
             </div>`
          : ""
      }

      <div id="update-progress-slot">${buildUpdateProgressHtml()}</div>

      ${statusCard}
    </div>
  `;
}

// ---- Keyboard bindings (#274) --------------------------------------------------------------
// Bindings are physical keys (scancodes): the stand-in gamepad's WASD cluster is the same
// positions on AZERTY and QWERTZ. The layout setting picks the keycap labels and which keys the
// *mnemonic* defaults (X, Y, left trigger) use; positional defaults and anything rebound never
// move. Capturing a key sends `KeyboardEvent.code` (a position); the backend (`keys.rs`) stores
// the scancode. For `auto` the backend detects the layout from the probe below.

// The five positions that tell QWERTY, AZERTY and QWERTZ apart, as the host labels them.
function hostProbe() {
  const m = state.keys.layoutMap;
  if (!m) return null;
  const probe = {};
  for (const code of ["KeyQ", "KeyW", "KeyY", "KeyA", "KeyZ"]) {
    const v = m.get(code);
    if (typeof v === "string") probe[code] = v;
  }
  return probe;
}

function detectedKeyLayout() {
  const d = state.keys.view?.detected;
  return d ? d.toUpperCase() : null;
}

function keyLabel(k) {
  const auto = (state.config.key_layout || "auto") === "auto";
  const host = auto && k.dom_code && state.keys.layoutMap ? state.keys.layoutMap.get(k.dom_code) : null;
  const text = host && host.length ? host : k.label;
  return text.length === 1 ? text.toUpperCase() : text;
}

async function refreshKeyView() {
  if (state.keys.loading) return;
  state.keys.loading = true;
  try {
    state.keys.view = await invoke("key_bindings_view", {
      overrides: state.config.key_bindings || {},
      layout: state.config.key_layout || "auto",
      host: hostProbe(),
    });
  } catch (e) {
    state.keys.failed = true; // do not retry on every render
    addToast("fault", "Key bindings:", e);
  } finally {
    state.keys.loading = false;
  }
  if (state.view === "settings") render();
}

function renderKeyboardPanel() {
  const cfg = state.config;
  const kv = state.keys.view;
  const layout = cfg.key_layout || "auto";
  const detected = detectedKeyLayout();
  const cap = state.keys.capture;
  const conflict = state.keys.conflict;
  const moved = kv?.moved_defaults || [];
  const movedSummary = !kv
    ? ""
    : moved.length
      ? `<p class="muted" style="margin:10px 0 0;font-size:12.5px;"><b>${esc((kv.effective_layout || "").toUpperCase())}</b> moves ${moved.length} default${moved.length === 1 ? "" : "s"} to the key with the same letter: ${moved.map((m) => `<b>${esc(m)}</b>`).join(", ")} (marked below). Keys you rebound stay where you put them.</p>`
      : `<p class="muted" style="margin:10px 0 0;font-size:12.5px;">No default moves on <b>${esc((kv.effective_layout || "").toUpperCase())}</b>: every default is on the same physical key as on QWERTY; only the labels differ.</p>`;
  const header = `
    <div class="panel-title">Keyboard (no gamepad)</div>
    <p class="muted" style="margin:0 0 12px;font-size:12.5px;">
      Without a gamepad, the keyboard drives a stand-in pad. Keys are bound by <b>physical position</b>, so the
      movement keys (WASD / IJKL, the arrows) stay on the same keys on AZERTY and QWERTZ, and so does anything
      you rebind. The layout decides which keys the defaults named after a letter use (X, Y and the left
      trigger follow the key labelled with their letter) and how keys are labelled.
      Changes apply the next time a game starts. F1-F12 are reserved for the overlay.
    </p>
    <div class="form-grid">
      <div class="form-label">Keyboard layout</div>
      <div class="form-row">
        <div class="segmented">
          ${["auto", "qwerty", "azerty", "qwertz"]
            .map((l) => `<button class="seg-btn ${layout === l ? "active" : ""}" data-key-layout="${l}" type="button">${l === "auto" ? "Auto" : l.toUpperCase()}</button>`)
            .join("")}
        </div>
        <span class="muted" style="font-size:12px;">${layout === "auto" ? (detected ? `Detected: ${detected}` : "Not detected: QWERTY defaults and host labels") : "Explicit layout"}</span>
      </div>
    </div>
    ${movedSummary}`;
  if (!kv) return `<div class="panel">${header}<div class="muted" style="margin-top:12px;">${state.keys.failed ? "Key bindings could not be loaded." : "Loading key bindings..."}</div></div>`;

  const banner = conflict
    ? `<div class="warm-card" style="margin:12px 0;">
         <div><b>${esc(conflict.keyLabel)}</b> is already <b>${esc(conflict.other)}</b>.</div>
         <div class="form-row" style="margin-top:8px;">
           <button class="btn btn-primary" id="btn-key-replace" type="button">Take it for ${esc(conflict.actionLabel)}</button>
           <button class="btn" id="btn-key-conflict-cancel" type="button">Keep as it was</button>
         </div>
       </div>`
    : "";
  const notes = (kv.notes || []).map((n) => `<div class="muted" style="font-size:12px;">${esc(n)}</div>`).join("");

  let lastGroup = null;
  const rows = kv.actions
    .map((a) => {
      const groupHead = a.group !== lastGroup ? `<div class="key-group">${esc(a.group)}</div>` : "";
      lastGroup = a.group;
      const keys = a.keys
        .map((k, i) => {
          const waiting = cap && cap.action === a.id && cap.slot === i;
          return `<span class="key-chip">
            <button class="kbd-btn ${waiting ? "key-waiting" : ""}" data-key-slot="${a.id}:${i}" type="button" title="Click, then press the new key">${waiting ? "Press a key..." : esc(keyLabel(k))}</button>
            <button class="kbd-btn" data-key-clear="${a.id}:${i}" type="button" title="Unbind" aria-label="Unbind ${esc(keyLabel(k))}">&times;</button>
          </span>`;
        })
        .join("");
      const addWaiting = cap && cap.action === a.id && cap.slot === a.keys.length;
      const add = a.keys.length < a.max_keys
        ? `<button class="kbd-btn ${addWaiting ? "key-waiting" : ""}" data-key-slot="${a.id}:${a.keys.length}" type="button">${addWaiting ? "Press a key..." : a.keys.length === 0 ? "Unbound: set key" : "+ key"}</button>`
        : "";
      const warn = a.conflicts_with.length ? `<span class="muted" style="color:var(--fault);font-size:12px;">Shares a key with ${esc(a.conflicts_with.join(", "))}</span>` : "";
      const reset = a.is_default ? "" : `<button class="btn btn-sm" data-key-reset="${a.id}" type="button" title="Back to the default key on this layout">Reset</button>`;
      const movedNote = a.default_moved
        ? `<span class="muted key-moved" style="font-size:12px;" title="This default follows the key labelled with its letter">default moved from ${esc(a.moved_from.map(keyLabel).join(" + "))}</span>`
        : "";
      return `${groupHead}<div class="key-row"><div class="key-action">${esc(a.label)}</div><div class="key-slots">${keys}${add}${movedNote}${warn}</div><div>${reset}</div></div>`;
    })
    .join("");
  return `
    <div class="panel">
      ${header}
      ${banner}
      <div class="key-table">${rows}</div>
      ${notes}
      <div class="form-row" style="margin-top:14px;">
        <button class="btn" id="btn-keys-reset-all" type="button" ${kv.all_default ? "disabled" : ""}>Reset all to defaults</button>
        ${cap ? `<span class="muted" style="font-size:12px;">Press the new key; <span class="kbd">Esc</span> cancels.</span>` : ""}
      </div>
    </div>`;
}

async function applyKeyEdit(op) {
  state.keys.capture = null;
  let r;
  try {
    r = await invoke("key_bindings_edit", {
      overrides: state.config.key_bindings || {},
      layout: state.config.key_layout || "auto",
      host: hostProbe(),
      op,
    });
  } catch (e) {
    addToast("fault", "Key bindings:", e);
    render();
    return;
  }
  state.keys.view = r.view;
  state.keys.conflict = null;
  if (r.status === "ok") {
    state.config.key_bindings = r.overrides;
    try {
      state.hardware = await invoke("save_config", { cfg: state.config });
    } catch (e) {
      addToast("fault", "Save failed:", e);
    }
    if (r.displaced) addToast("ok", "Key moved:", `It was ${r.displaced}; that action is now unbound.`);
  } else if (r.status === "conflict") {
    const action = r.view.actions.find((a) => a.id === op.action);
    const pressed = state.keys.lastCode ? state.keys.lastCode : "";
    state.keys.conflict = { op, other: r.conflict, actionLabel: action ? action.label : op.action, keyLabel: pressed };
  } else if (r.status === "reserved") {
    addToast("fault", "Reserved key:", "F1-F12 open the in-game overlay and cannot be bound.");
  } else if (r.status === "unknown_key") {
    addToast("fault", "Unknown key:", "That key cannot be bound.");
  } else {
    addToast("fault", "Key bindings:", `Not applied (${r.status}).`);
  }
  render();
}

function bindKeyboardHandlers(root) {
  root.querySelectorAll("[data-key-layout]").forEach((btn) => {
    btn.onclick = async () => {
      state.config.key_layout = btn.dataset.keyLayout;
      state.keys.conflict = null;
      try {
        state.hardware = await invoke("save_config", { cfg: state.config });
      } catch (e) {
        addToast("fault", "Save failed:", e);
      }
      state.keys.view = null;
      state.keys.failed = false;
      render();
    };
  });
  root.querySelectorAll("[data-key-slot]").forEach((btn) => {
    btn.onclick = () => {
      const [action, slot] = btn.dataset.keySlot.split(":");
      state.keys.capture = { action, slot: Number(slot) };
      state.keys.conflict = null;
      render();
    };
  });
  root.querySelectorAll("[data-key-clear]").forEach((btn) => {
    btn.onclick = () => {
      const [action, slot] = btn.dataset.keyClear.split(":");
      applyKeyEdit({ op: "clear", action, slot: Number(slot) });
    };
  });
  root.querySelectorAll("[data-key-reset]").forEach((btn) => {
    btn.onclick = () => applyKeyEdit({ op: "reset_action", action: btn.dataset.keyReset });
  });
  const on = (id, fn) => {
    const el = root.querySelector(`#${id}`);
    if (el) el.onclick = fn;
  };
  on("btn-keys-reset-all", () => applyKeyEdit({ op: "reset_all" }));
  on("btn-key-replace", () => {
    const c = state.keys.conflict;
    if (c) applyKeyEdit({ ...c.op, replace: true });
  });
  on("btn-key-conflict-cancel", () => {
    state.keys.conflict = null;
    render();
  });
}

// ---- Controllers (#284) ---------------------------------------------------------------------
// The remap, feel and device settings live in `state.config.controller` (`ControllerSettings`);
// every remap edit goes through `controllers_edit` (`controllers.rs`), the same code the runtime
// resolves profiles with. Targets are the same actions the keyboard binds (#274). Detection reads
// Linux sysfs, or on Windows the HID interfaces and XInput slots the runtime itself enumerates
// (attributes only; nothing is read or written). Lightbar color and trigger haptics stay in
// Overlay & Profiles -> Custom, because the Series profiles lock them.

// Browser "standard" Gamepad API button index -> SDL control id (6 and 7 are the triggers,
// which are axes here; 17 is the touchpad click where the browser reports it).
const STANDARD_GAMEPAD_CONTROLS = [
  "a", "b", "x", "y", "leftshoulder", "rightshoulder", null, null, "back", "start",
  "leftstick", "rightstick", "dpup", "dpdown", "dpleft", "dpright", "guide", "touchpad",
];

function ctlSettings() {
  if (!state.config.controller) state.config.controller = {};
  return state.config.controller;
}

async function refreshControllerView() {
  if (state.ctl.loading) return;
  state.ctl.loading = true;
  try {
    state.ctl.view = await invoke("controllers_view", { settings: ctlSettings(), profile: state.ctl.profile });
    state.ctl.prompt = await invoke("controllers_prompt_status");
  } catch (e) {
    state.ctl.failed = true; // do not retry on every render
    addToast("fault", "Controllers:", e);
  } finally {
    state.ctl.loading = false;
  }
  if (state.view === "settings") render();
}

async function refreshControllerDevices() {
  state.ctl.detecting = true;
  render();
  try {
    state.ctl.detect = await invoke("controllers_detect", {
      mappingDb: ctlSettings().mapping_db || "",
      inputBackend: ctlSettings().input_backend || "auto",
    });
  } catch (e) {
    addToast("fault", "Controller detection:", e);
  } finally {
    state.ctl.detecting = false;
  }
  if (state.view === "settings") render();
}

async function saveControllerSettings() {
  try {
    state.hardware = await invoke("save_config", { cfg: state.config });
  } catch (e) {
    addToast("fault", "Save failed:", e);
  }
  await refreshControllerView();
}

async function applyControllerEdit(op) {
  let r;
  try {
    r = await invoke("controllers_edit", { settings: ctlSettings(), profile: state.ctl.profile, op });
  } catch (e) {
    addToast("fault", "Controllers:", e);
    return;
  }
  state.ctl.view = r.view;
  if (r.status === "ok") {
    state.config.controller = r.settings;
    try {
      state.hardware = await invoke("save_config", { cfg: state.config });
    } catch (e) {
      addToast("fault", "Save failed:", e);
    }
  } else {
    addToast("fault", "Controllers:", `Not applied (${r.status}).`);
  }
  render();
}

function featureBadges(features, compact) {
  return features
    .filter((f) => f.state !== "absent")
    .map((f) => {
      const tip = f.state === "driven" ? (f.detail ? `Driven: ${f.detail}` : "Driven") : `Not driven: ${f.detail}`;
      const mark = f.state === "driven" ? "" : " (off)";
      return `<span class="chip ctl-feature ctl-${f.state}" title="${esc(tip)}">${esc(f.label)}${compact ? "" : mark}</span>`;
    })
    .join("");
}

const MAPPING_TEXT = {
  not_needed: "Read through XInput",
  built_in: "Built-in mapping",
  user: "Mapping from your file",
  missing: "No mapping line: add one to your mapping file to use it in HID mode",
};

const BUS_TEXT = { bluetooth: "Bluetooth", usb: "USB", wireless: "Wireless" };

function renderControllerDevices() {
  const d = state.ctl.detect;
  const body = !d
    ? `<div class="muted" style="font-size:12.5px;">Press Refresh to list connected controllers.</div>`
    : !d.supported || !d.devices.length
      ? `<div class="muted" style="font-size:12.5px;">${esc(d.message)}</div>`
      : d.devices
          .map(
            (dev) => `
          <div class="ctl-device">
            <div><b>${esc(dev.family.label)}</b> <span class="muted" style="font-size:12px;">${esc(dev.name)}${dev.vendor ? ` &middot; ${esc(dev.vendor)}:${esc(dev.product)}` : ""} &middot; ${BUS_TEXT[dev.bus] || "Other bus"}${dev.slot != null ? ` &middot; XInput slot ${dev.slot + 1}` : ""}</span></div>
            <div class="muted" style="font-size:12px;${dev.mapping === "missing" ? "color:var(--fault);" : ""}">${esc(MAPPING_TEXT[dev.mapping] || dev.mapping)}</div>
            ${dev.note ? `<div class="muted" style="font-size:12px;">${esc(dev.note)}</div>` : ""}
            <div class="ctl-features">${featureBadges(dev.family.features, false)}</div>
          </div>`
          )
          .join("");
  return `
    <div class="form-row" style="justify-content:space-between;margin-top:4px;">
      <div style="font-weight:700;">Connected controllers</div>
      <button class="btn btn-sm" id="btn-ctl-detect" type="button" ${state.ctl.detecting ? "disabled" : ""}>${state.ctl.detecting ? "Scanning..." : "Refresh"}</button>
    </div>
    ${body}`;
}

// ---- Calibration (#297) ----------------------------------------------------------------------
// One calibration per pad (key `vvvv:pppp[:serial]`, the ids and serial the runtime looks it up
// with) or "All controllers" (`all`). Every edit goes through `controllers_edit`
// (`set_calibration` / `reset_calibration` / `forget_calibration`), and the live view's shaped
// dot comes from `controllers_cal_preview`, the core model a run applies: the page never computes
// the shaping itself. Live axes come from the web view's Gamepad API (the reading "find a button"
// uses); without it, or without a pad it sees, the captures are disabled with the reason.

const CAL_SIZE = 110;

function calDevices() {
  const devices = [{ key: "all", label: "All controllers" }];
  const seen = new Set(["all"]);
  for (const d of state.ctl.detect?.devices || []) {
    if (!d.cal_key || seen.has(d.cal_key)) continue;
    seen.add(d.cal_key);
    devices.push({ key: d.cal_key, label: `${d.family.label} (${d.name || d.cal_key})`, vendor: d.vendor, product: d.product });
  }
  for (const key of Object.keys(ctlSettings().calibration || {})) {
    if (seen.has(key)) continue;
    seen.add(key);
    const [vendor, product] = key.split(":");
    devices.push({ key, label: `${key} (not connected)`, vendor, product });
  }
  return devices;
}

// Vendor and product from a Gamepad API id: Chromium / WebView2 "(... Vendor: 054c Product: 0ce6)",
// Firefox / WebKit "054c-0ce6-Name".
function padIds(id) {
  const m = /Vendor:\s*([0-9a-f]{1,4})\s+Product:\s*([0-9a-f]{1,4})/i.exec(id) || /^([0-9a-f]{1,4})-([0-9a-f]{1,4})-/i.exec(id);
  return m ? [m[1].toLowerCase().padStart(4, "0"), m[2].toLowerCase().padStart(4, "0")] : null;
}

function browserPads() {
  if (typeof navigator.getGamepads !== "function") return [];
  return Array.from(navigator.getGamepads() || []).filter(Boolean);
}

// The selected device's entry in the device list (null for "All controllers").
function calDevice() {
  return calDevices().find((d) => d.key === state.cal.device) || null;
}

// The browser pads that are the selected device: those whose Gamepad id carries its vendor and product.
function calMatchingPads() {
  const dev = calDevice();
  if (!dev || !dev.vendor) return [];
  const want = `${String(dev.vendor).toLowerCase().padStart(4, "0")}:${String(dev.product).toLowerCase().padStart(4, "0")}`;
  return browserPads().filter((p) => (padIds(p.id) || []).join(":") === want);
}

// The browser pad shown for the device: the user's pick among the pads with its ids, else the first of those.
// INVARIANT (#297): a capture reads only a pad whose ids match the selected device, never "the first pad", or
// another pad's centre and range could be saved under this device. "All controllers" shows any pad (live view
// only; captures are blocked there).
function calPad() {
  const pads = state.cal.device === "all" ? browserPads() : calMatchingPads();
  return pads.find((p) => p.index === state.cal.pad) || pads[0] || null;
}

// A browser pad's reading in the runtime's order: sticks with Y up, triggers 0..1.
function padAxes(pad) {
  const a = (i) => Number(pad.axes[i] || 0);
  const t = (i) => Number(pad.buttons[i]?.value || 0);
  return [a(0), -a(1), a(2), -a(3), t(6), t(7)];
}

// Why the captures cannot run now ("" when they can).
function calCaptureBlock() {
  if (typeof navigator.getGamepads !== "function") return "This launcher's web view has no Gamepad API, so it cannot read live axes; set the values by hand.";
  if (state.cal.device === "all") return "Centre and range belong to one pad: choose it above.";
  const dev = calDevice();
  if (!dev || !dev.vendor) return "This device's vendor and product ids are not known, so the web view's pads cannot be matched to it; set the values by hand.";
  const pad = calPad();
  if (!pad) return `The web view sees no pad with this device's ids (${dev.vendor}:${dev.product}): press a button on it, or set the values by hand.`;
  if (pad.mapping !== "standard") return "The web view does not report this pad in the standard layout, so its axes cannot be told apart; set the values by hand.";
  return "";
}

async function loadCalibration() {
  const key = state.cal.device;
  try {
    const cal = await invoke("controllers_cal_get", { settings: ctlSettings(), device: key });
    state.cal.draft = cal;
    state.cal.loadedFor = key;
  } catch (e) {
    addToast("fault", "Calibration:", e);
  }
  if (state.view === "settings") render();
}

async function saveCalibration(op) {
  await applyControllerEdit(op);
  await loadCalibration();
}

function gateShape(gate, r, cls) {
  const c = CAL_SIZE / 2;
  const k = (CAL_SIZE / 2 - 6) * r;
  if (gate === "square") return `<rect class="${cls}" x="${c - k}" y="${c - k}" width="${2 * k}" height="${2 * k}"/>`;
  if (gate === "octagon") {
    const pts = Array.from({ length: 8 }, (_, i) => `${c + k * Math.cos((i * Math.PI) / 4)},${c - k * Math.sin((i * Math.PI) / 4)}`).join(" ");
    return `<polygon class="${cls}" points="${pts}"/>`;
  }
  return `<circle class="${cls}" cx="${c}" cy="${c}" r="${k}"/>`;
}

function stickSvg(id, stick) {
  const c = CAL_SIZE / 2;
  return `<svg class="cal-stick" viewBox="0 0 ${CAL_SIZE} ${CAL_SIZE}" width="${CAL_SIZE}" height="${CAL_SIZE}" aria-label="${id} stick">
    <rect class="cal-bg" x="0" y="0" width="${CAL_SIZE}" height="${CAL_SIZE}"/>
    ${gateShape(stick.gate, 1, "cal-gate")}
    ${gateShape(stick.gate, stick.outer, "cal-outer")}
    ${stick.deadzone > 0 ? gateShape(stick.gate, stick.deadzone, "cal-dead") : ""}
    <circle class="cal-raw" id="cal-${id}-raw" cx="${c}" cy="${c}" r="3"/>
    <circle class="cal-out" id="cal-${id}-out" cx="${c}" cy="${c}" r="4"/>
  </svg>`;
}

function triggerBar(id, t) {
  return `<div class="cal-trigger"><div class="cal-trigger-dead" style="width:${t.deadzone * 100}%"></div><div class="cal-trigger-max" style="left:${t.max * 100}%"></div><div class="cal-trigger-raw" id="cal-${id}-raw"></div><div class="cal-trigger-out" id="cal-${id}-out"></div></div>`;
}

function calSlider(path, label, min, max, value, tip) {
  return `<div class="form-label">${esc(label)} ${hintTip(tip)}</div>
    <div class="form-row"><input type="range" data-cal="${path}" min="${min}" max="${max}" step="0.01" value="${value}"><span class="muted" data-cal-label="${path}">${Math.round(value * 100)}%</span></div>`;
}

function renderCalibration(cv) {
  const lim = cv.calibration;
  const devices = calDevices();
  if (!devices.some((d) => d.key === state.cal.device)) state.cal.device = "all";
  if (state.cal.loadedFor !== state.cal.device && !state.cal.loading) {
    state.cal.loading = true;
    loadCalibration().finally(() => (state.cal.loading = false));
  }
  const cal = state.cal.draft;
  const own = state.cal.device !== "all" && (ctlSettings().calibration || {})[state.cal.device];
  const block = calCaptureBlock();
  const pads = state.cal.device === "all" ? browserPads() : calMatchingPads();
  const pad = calPad();
  const cap = state.cal.capture;
  const stickControls = (side, name) => {
    const st = cal[side];
    return `<div class="cal-col">
      <div style="font-weight:700;margin-bottom:6px;">${name} stick</div>
      ${stickSvg(side, st)}
      <div class="form-grid cal-grid">
        ${calSlider(`${side}.deadzone`, "Dead zone", 0, lim.max_deadzone, st.deadzone, "Radial: deflection up to here reads as centred. 0 is the pad as it reports.")}
        ${calSlider(`${side}.anti_deadzone`, "Anti-dead zone", 0, lim.max_anti_deadzone, st.anti_deadzone, "Where the output starts just past the dead zone, for a title that has its own dead zone. 0 is off.")}
        ${calSlider(`${side}.outer`, "Outer range", Math.min(1, st.deadzone + lim.min_span), 1, st.outer, "Deflection that already reads as full. 100% is the pad as it reports.")}
        <div class="form-label">Gate ${hintTip("The shape of the stick's gate: where full deflection is in each direction. It moves the dead zone and outer range, not the reading itself.")}</div>
        <div class="segmented">${lim.gates.map((g) => `<button class="seg-btn ${st.gate === g ? "active" : ""}" data-cal-gate="${side}" data-gate="${g}" type="button">${g[0].toUpperCase() + g.slice(1)}</button>`).join("")}</div>
      </div>
    </div>`;
  };
  const triggerControls = (side, name) => {
    const t = cal[side];
    return `<div class="cal-col">
      <div style="font-weight:700;margin-bottom:6px;">${name}</div>
      ${triggerBar(side, t)}
      <div class="form-grid cal-grid">
        ${calSlider(`${side}.deadzone`, "Dead zone", 0, lim.max_deadzone, t.deadzone, "Pull up to here reads as released.")}
        ${calSlider(`${side}.max`, "Full at", Math.min(1, t.deadzone + lim.min_span), 1, t.max, "Pull that already reads as full. 100% is the pad as it reports.")}
      </div>
    </div>`;
  };
  return `
    <div style="margin-top:18px;">
      <div class="form-row" style="justify-content:space-between;">
        <div class="form-row">
          <span style="font-weight:700;">Calibration</span>
          ${hintTip("Per pad: centre, range, dead zone, anti-dead zone, outer range, gate and trigger range, applied to every input backend the same way. A Switch Pro's own factory calibration is applied first (read from the pad over HID; under the SDL3 backend SDL applies it). Captures read the pad through the launcher's web view, which may calibrate a little differently from a run; check the result in game.")}
          <select class="select" id="sel-cal-device">${devices.map((d) => `<option value="${esc(d.key)}" ${d.key === state.cal.device ? "selected" : ""}>${esc(d.label)}${(ctlSettings().calibration || {})[d.key] ? " *" : ""}</option>`).join("")}</select>
        </div>
        <div class="form-row">
          <button class="btn btn-sm" id="btn-cal-reset" type="button" title="${state.cal.device === "all" ? "Every value back to the pad as it reports" : "This pad's own layer back to the identity: the pad as it reports, with its factory calibration"}">${state.cal.device === "all" ? "Reset" : "Reset to factory"}</button>
          ${own ? `<button class="btn btn-sm" id="btn-cal-forget" type="button">Use All controllers' settings</button>` : ""}
        </div>
      </div>
      ${
        !cal
          ? `<div class="muted" style="font-size:12.5px;">Loading calibration...</div>`
          : `
      <div class="form-row" style="margin-top:8px;gap:8px;flex-wrap:wrap;">
        <span class="muted" style="font-size:12px;">Live from:</span>
        <select class="select" id="sel-cal-pad" ${pads.length ? "" : "disabled"}>${pads.length ? pads.map((p) => `<option value="${p.index}" ${pad && p.index === pad.index ? "selected" : ""}>${esc(p.id)}</option>`).join("") : `<option>${state.cal.device === "all" ? "No pad seen by the web view" : "No pad with this device's ids"}</option>`}</select>
        <button class="btn btn-sm" id="btn-cal-center" type="button" ${block || cap ? `disabled title="${esc(block || "A capture is running")}"` : ""}>Capture centre</button>
        <button class="btn btn-sm" id="btn-cal-range" type="button" ${block || (cap && cap.kind !== "range") ? `disabled title="${esc(block || "A capture is running")}"` : ""}>${cap && cap.kind === "range" ? "Done: save range" : "Capture range"}</button>
      </div>
      <div class="muted" style="font-size:12px;margin-top:4px;" id="cal-status">${esc(cap ? (cap.kind === "center" ? "Leave both sticks and triggers at rest..." : "Rotate both sticks around their gates a few times and pull both triggers fully, then press Done.") : block)}</div>
      <div class="cal-row">${stickControls("left", "Left")}${stickControls("right", "Right")}</div>
      <div class="cal-row">${triggerControls("left_trigger", "Left trigger")}${triggerControls("right_trigger", "Right trigger")}</div>
      <div class="muted" style="font-size:12px;">Centre / range: left X ${cal.left.x.center.toFixed(3)} (${cal.left.x.min.toFixed(2)}..${cal.left.x.max.toFixed(2)}), Y ${cal.left.y.center.toFixed(3)} (${cal.left.y.min.toFixed(2)}..${cal.left.y.max.toFixed(2)}); right X ${cal.right.x.center.toFixed(3)} (${cal.right.x.min.toFixed(2)}..${cal.right.x.max.toFixed(2)}), Y ${cal.right.y.center.toFixed(3)} (${cal.right.y.min.toFixed(2)}..${cal.right.y.max.toFixed(2)}). Grey: the pad's reading; filled: what the title gets.</div>`
      }
    </div>`;
}

function stopCalibrationLive() {
  if (state.cal.frame) cancelAnimationFrame(state.cal.frame);
  state.cal.frame = null;
  state.cal.capture = null;
}

// The live loop: reads the pad, feeds a running capture, and draws the reading and the core
// model's output. Stops itself when the calibration view is gone.
function calibrationTick() {
  state.cal.frame = null;
  if (state.view !== "settings" || !document.getElementById("cal-left-raw")) return;
  const pad = calPad();
  if (pad && state.cal.draft) {
    const axes = padAxes(pad);
    feedCapture(axes);
    drawCal("raw", axes);
    if (!state.cal.inFlight) {
      state.cal.inFlight = true;
      invoke("controllers_cal_preview", { cal: state.cal.draft, axes })
        .then((out) => drawCal("out", out))
        .catch(() => {})
        .finally(() => (state.cal.inFlight = false));
    }
  }
  state.cal.frame = requestAnimationFrame(calibrationTick);
}

function drawCal(kind, axes) {
  const c = CAL_SIZE / 2;
  const k = CAL_SIZE / 2 - 6;
  for (const [side, x, y] of [["left", axes[0], axes[1]], ["right", axes[2], axes[3]]]) {
    const dot = document.getElementById(`cal-${side}-${kind}`);
    if (dot) {
      dot.setAttribute("cx", c + x * k);
      dot.setAttribute("cy", c - y * k);
    }
  }
  for (const [side, v] of [["left_trigger", axes[4]], ["right_trigger", axes[5]]]) {
    const bar = document.getElementById(`cal-${side}-${kind}`);
    if (bar) bar.style.width = `${Math.max(0, Math.min(1, v)) * 100}%`;
  }
}

function feedCapture(axes) {
  const cap = state.cal.capture;
  if (!cap) return;
  if (cap.kind === "center") {
    cap.sum = cap.sum.map((v, i) => v + axes[i]);
    cap.n += 1;
    if (performance.now() - cap.started > 1000 && cap.n > 10) finishCenter(cap);
  } else {
    cap.min = cap.min.map((v, i) => Math.min(v, axes[i]));
    cap.max = cap.max.map((v, i) => Math.max(v, axes[i]));
  }
}

function finishCenter(cap) {
  state.cal.capture = null;
  const mean = cap.sum.map((v) => v / cap.n);
  const cal = structuredClone(state.cal.draft);
  [cal.left.x.center, cal.left.y.center, cal.right.x.center, cal.right.y.center] = mean.slice(0, 4);
  saveCalibration({ op: "set_calibration", device: state.cal.device, cal });
}

function finishRange(cap) {
  state.cal.capture = null;
  const cal = structuredClone(state.cal.draft);
  const span = state.ctl.view?.calibration?.min_span ?? 0.05;
  const axes = [cal.left.x, cal.left.y, cal.right.x, cal.right.y];
  let short = 0;
  axes.forEach((a, i) => {
    // A side that did not move past the centre keeps its range.
    if (cap.min[i] < a.center - span) a.min = cap.min[i];
    else short++;
    if (cap.max[i] > a.center + span) a.max = cap.max[i];
    else short++;
  });
  for (const [t, i] of [[cal.left_trigger, 4], [cal.right_trigger, 5]]) {
    if (cap.max[i] > t.deadzone + span) t.max = cap.max[i];
  }
  if (short) addToast("fault", "Calibration:", `${short} stick direction(s) did not move; their range is unchanged.`);
  saveCalibration({ op: "set_calibration", device: state.cal.device, cal });
}

function bindCalibrationHandlers(root) {
  if (state.cal.draft && !state.cal.frame && root.querySelector("#cal-left-raw")) state.cal.frame = requestAnimationFrame(calibrationTick);
  const dev = root.querySelector("#sel-cal-device");
  if (dev) {
    dev.onchange = () => {
      stopCalibrationLive();
      state.cal.device = dev.value;
      state.cal.pad = null;
      state.cal.draft = null;
      state.cal.loadedFor = null;
      render();
    };
  }
  const padSel = root.querySelector("#sel-cal-pad");
  if (padSel) padSel.onchange = () => {
    state.cal.pad = Number(padSel.value);
    render();
  };
  const on = (id, fn) => {
    const el = root.querySelector(`#${id}`);
    if (el) el.onclick = fn;
  };
  on("btn-cal-reset", () => saveCalibration({ op: "reset_calibration", device: state.cal.device }));
  on("btn-cal-forget", () => saveCalibration({ op: "forget_calibration", device: state.cal.device }));
  on("btn-cal-center", () => {
    state.cal.capture = { kind: "center", sum: [0, 0, 0, 0, 0, 0], n: 0, started: performance.now() };
    render();
  });
  on("btn-cal-range", () => {
    const cap = state.cal.capture;
    if (cap && cap.kind === "range") finishRange(cap);
    else {
      state.cal.capture = { kind: "range", min: [1, 1, 1, 1, 1, 1], max: [-1, -1, -1, -1, 0, 0], started: performance.now() };
      render();
    }
  });
  root.querySelectorAll("[data-cal-gate]").forEach((btn) => {
    btn.onclick = () => {
      const cal = structuredClone(state.cal.draft);
      cal[btn.dataset.calGate].gate = btn.dataset.gate;
      saveCalibration({ op: "set_calibration", device: state.cal.device, cal });
    };
  });
  root.querySelectorAll("[data-cal]").forEach((el) => {
    const [side, field] = el.dataset.cal.split(".");
    el.oninput = () => {
      // Live: the preview follows the slider before it is saved.
      state.cal.draft[side][field] = Number(el.value);
      const l = root.querySelector(`[data-cal-label="${el.dataset.cal}"]`);
      if (l) l.textContent = `${Math.round(Number(el.value) * 100)}%`;
    };
    el.onchange = () => saveCalibration({ op: "set_calibration", device: state.cal.device, cal: state.cal.draft });
  });
}

function renderControllersPanel() {
  const s = ctlSettings();
  const cv = state.ctl.view;
  const header = `
    <div class="panel-title">Controllers</div>
    <p class="muted" style="margin:0 0 12px;font-size:12.5px;">
      Xbox pads are read through XInput (impulse triggers through Windows.Gaming.Input on native Windows; not under Wine / Proton). DualSense, DualShock 4, DualShock 3 and Switch Pro pads are read directly,
      and other pads through a mapping line (SDL GameControllerDB format) from your own file.
      Remaps apply per controller family on top of "All controllers"; calibration (dead zones, centre, range) applies per pad on top of "All controllers". Changes apply the next time a game starts.
      Lightbar color and trigger haptics are in Overlay &amp; Profiles, Custom.
    </p>`;
  if (!cv) return `<div class="panel">${header}<div class="muted">${state.ctl.failed ? "Controller settings could not be loaded." : "Loading controller settings..."}</div></div>`;

  const targetOptions = (current) =>
    [`<option value="none" ${current === "none" ? "selected" : ""}>Nothing</option>`]
      .concat(cv.targets.map((t) => `<option value="${t.id}" ${current === t.id ? "selected" : ""}>${esc(t.group)}: ${esc(t.label)}</option>`))
      .join("");
  const targetLabel = (id) => (id === "none" ? "Nothing" : cv.targets.find((t) => t.id === id)?.label || id);
  const profile = cv.profiles.find((p) => p.key === cv.profile);
  const family = cv.families.find((f) => f.id === cv.profile);
  const listen = state.ctl.listen;
  const padApi = typeof navigator.getGamepads === "function";

  const controls = cv.controls
    .map((c) => {
      const changed = c.target !== c.inherited;
      const focus = state.ctl.focus === c.id;
      return `<div class="key-row ${focus ? "ctl-focus" : ""}">
        <div class="key-action">${esc(c.label)}${c.extra ? ` <span class="muted" style="font-size:11px;">extra</span>` : ""}</div>
        <div class="key-slots">
          <select class="select ctl-select" data-ctl-target="${c.id}">${targetOptions(c.target)}</select>
          ${changed ? `<span class="muted" style="font-size:12px;">was ${esc(targetLabel(c.inherited))}</span>` : ""}
        </div>
        <div>${changed ? `<button class="btn btn-sm" data-ctl-revert="${c.id}" data-ctl-to="${c.inherited}" type="button">Reset</button>` : ""}</div>
      </div>`;
    })
    .join("");
  const axisLabel = (id) => cv.axes.find((a) => a.id === id)?.label || id;
  const axes = cv.axes
    .map((a) => {
      const changed = a.source !== a.inherited_source || a.inverted !== a.inherited_inverted;
      return `<div class="key-row">
        <div class="key-action">${esc(a.label)}</div>
        <div class="key-slots">
          <select class="select ctl-select" data-ctl-axis="${a.id}">
            ${cv.axis_ids.map((id) => `<option value="${id}" ${a.source === id ? "selected" : ""}>${esc(axisLabel(id))}</option>`).join("")}
          </select>
          <label class="form-row" style="cursor:pointer;gap:6px;"><input type="checkbox" data-ctl-invert="${a.id}" ${a.inverted ? "checked" : ""}><span style="font-size:12.5px;">Invert</span></label>
        </div>
        <div>${changed ? `<button class="btn btn-sm" data-ctl-axis-revert="${a.id}" data-ctl-to="${a.inherited_source}" data-ctl-inv="${a.inherited_inverted}" type="button">Reset</button>` : ""}</div>
      </div>`;
    })
    .join("");
  const notes = (cv.notes || []).map((n) => `<div class="muted" style="font-size:12px;">${esc(n)}</div>`).join("");
  const db = state.ctl.dbCheck;
  const prompt = state.ctl.prompt;
  const gain = Number(state.config.rumble_gain_db ?? 0);

  return `
    <div class="panel">
      ${header}
      ${renderControllerDevices()}

      <div class="form-grid" style="margin-top:16px;">
        <div class="form-label">Prompt style ${hintTip("Which button glyphs a title profile or mod hook should show. Auto follows the pad in slot 1. The run publishes the result to prompt-style.txt in the launcher's config folder; Boxon ships no glyphs itself.")}</div>
        <div class="form-row">
          <div class="segmented">
            ${cv.prompt_styles
              .map((p) => `<button class="seg-btn ${(s.prompt_style || "auto") === p ? "active" : ""}" data-ctl-prompt="${p}" type="button">${p === "playstation" ? "PlayStation" : p[0].toUpperCase() + p.slice(1)}</button>`)
              .join("")}
          </div>
          <span class="muted" style="font-size:12px;">${prompt && prompt.published ? `Last run: ${esc(prompt.style)} (slot 1: ${esc(prompt.slot0)})` : "Not published yet"}</span>
        </div>

        <div class="form-label">Player LEDs ${hintTip("DualSense, DualShock 3 and Switch Pro / Joy-Con (Bluetooth) player lights show the pad's slot, as the console does. The DualShock 4 has no player lights; Xbox 360 pads light their own ring.")}</div>
        <div class="segmented">
          ${cv.player_leds
            .map((p) => `<button class="seg-btn ${(s.player_leds || "slot") === p ? "active" : ""}" data-ctl-leds="${p}" type="button">${p === "slot" ? "Show slot" : "Off"}</button>`)
            .join("")}
        </div>

        <div class="form-label">Input backend ${hintTip("How a run under Wine or Proton reads pads (#296). Auto: Boxon's SDL3 library when it and SDL3 are installed (impulse triggers, paddles, adaptive triggers, hot-plug, one owner per pad), else Wine's HID / XInput path. Native is Windows' own path (and Windows.Gaming.Input impulse triggers) on Windows; under Wine it means HID. The run's log says what it picked and why.")}</div>
        <div class="form-row">
          <div class="segmented">
            ${(cv.input_backends || [])
              .map((b) => `<button class="seg-btn ${(s.input_backend || "auto") === b ? "active" : ""}" data-ctl-backend="${b}" type="button">${{ auto: "Auto", unixlib: "SDL3 library", hid: "Wine HID", native: "Native" }[b] || esc(b)}</button>`)
              .join("")}
          </div>
          <span class="muted" style="font-size:12px;">${cv.input_backend ? `A run here would use: ${esc({ unixlib: "SDL3 library", hid: "Wine HID / XInput", native: "native Windows" }[cv.input_backend] || cv.input_backend)}` : ""}</span>
        </div>

        <div class="form-label">Nintendo buttons ${hintTip("Off (console behaviour): the bottom face button is A on every pad. On: Switch pads are read by their labels, so the button marked A (on the right) is A.")}</div>
        <label class="form-row" style="cursor:pointer;"><input id="chk-ctl-nintendo" type="checkbox" ${s.nintendo_labels ? "checked" : ""}><span>Read Switch pads by label</span></label>

        <div class="form-label">Rumble strength ${hintTip("Gain on every rumble motor and trigger effect, XInput and HID pads alike (BOXON_HAPTICS_GAIN_DB). 0 dB is unchanged.")}</div>
        <div class="form-row"><input id="rng-ctl-gain" type="range" min="-30" max="6" step="1" value="${gain}"><span class="muted" id="lbl-ctl-gain">${gain > 0 ? "+" : ""}${gain} dB</span></div>

        <div class="form-label">Mapping file ${hintTip("Your own SDL GameControllerDB-format file. Its Windows lines override Boxon's built-in ones; pads without a built-in line (8BitDo in D-input mode, Joy-Con, other HID pads) need one here.")}</div>
        <div class="form-row">
          <input class="input grow" id="inp-ctl-db" type="text" value="${esc(s.mapping_db || "")}" placeholder="None (built-in lines only)">
          <button class="btn" id="btn-ctl-db-browse" type="button">Browse...</button>
          <button class="btn" id="btn-ctl-db-check" type="button">Check</button>
        </div>
        ${db ? `<div></div><div class="muted" style="font-size:12px;${db.ok ? "" : "color:var(--fault);"}">${esc(db.message)}${db.errors.slice(0, 5).map((e) => `<div>${esc(e)}</div>`).join("")}</div>` : ""}
      </div>

      ${renderCalibration(cv)}

      <div class="form-row" style="margin-top:18px;justify-content:space-between;">
        <div class="form-row">
          <span style="font-weight:700;">Remap</span>
          <select class="select" id="sel-ctl-profile">
            ${cv.profiles.map((p) => `<option value="${p.key}" ${p.key === cv.profile ? "selected" : ""}>${esc(p.label)}${p.customized ? " *" : ""}</option>`).join("")}
          </select>
        </div>
        <div class="form-row">
          <button class="btn btn-sm" id="btn-ctl-listen" type="button" ${padApi ? "" : 'disabled title="This launcher\'s web view has no Gamepad API; pick the control from the list."'}>${listen ? "Press a button on the pad..." : "Find a button by pressing it"}</button>
          <button class="btn btn-sm" id="btn-ctl-reset-profile" type="button" ${profile && profile.customized ? "" : "disabled"}>Reset ${esc(profile ? profile.label : "")}</button>
        </div>
      </div>
      ${family ? `<div class="ctl-features" style="margin-top:6px;">${featureBadges(family.features, false)}</div>` : ""}
      <div class="key-table" style="margin-top:8px;"><div class="key-group">Buttons</div>${controls}<div class="key-group">Axes</div>${axes}</div>
      ${notes}
      <details style="margin-top:14px;">
        <summary class="muted" style="cursor:pointer;font-size:12.5px;">Supported controllers and features</summary>
        ${cv.families
          .map((f) => `<div class="ctl-device"><div><b>${esc(f.label)}</b> <span class="muted" style="font-size:12px;">${esc(f.group)}</span></div><div class="ctl-features">${featureBadges(f.features, false)}</div></div>`)
          .join("")}
      </details>
    </div>`;
}

function stopPadListen() {
  if (state.ctl.listen) cancelAnimationFrame(state.ctl.listen.frame);
  state.ctl.listen = null;
}

function startPadListen() {
  const pressed = () =>
    Array.from(navigator.getGamepads() || [])
      .filter(Boolean)
      .map((p) => p.buttons.map((b) => b.pressed));
  const baseline = pressed();
  const started = performance.now();
  const tick = () => {
    if (!state.ctl.listen) return;
    const now = pressed();
    for (let pi = 0; pi < now.length; pi++) {
      const idx = now[pi].findIndex((down, i) => down && !(baseline[pi] && baseline[pi][i]));
      if (idx >= 0) {
        stopPadListen();
        const control = STANDARD_GAMEPAD_CONTROLS[idx];
        if (control) {
          state.ctl.focus = control;
          render();
          document.querySelector(`[data-ctl-target="${control}"]`)?.focus();
        } else {
          addToast("fault", "Controllers:", idx === 6 || idx === 7 ? "Triggers are axes: remap them under Axes." : "The browser does not name that button; pick it from the list.");
          render();
        }
        return;
      }
    }
    if (performance.now() - started > 10000) {
      stopPadListen();
      addToast("fault", "Controllers:", "No button press seen. The web view may not see this pad; pick the control from the list.");
      render();
      return;
    }
    state.ctl.listen.frame = requestAnimationFrame(tick);
  };
  state.ctl.listen = { frame: requestAnimationFrame(tick) };
}

function bindControllerHandlers(root) {
  const s = ctlSettings();
  const setAndSave = (fn) => {
    fn();
    saveControllerSettings();
  };
  root.querySelectorAll("[data-ctl-prompt]").forEach((btn) => {
    btn.onclick = () => setAndSave(() => (s.prompt_style = btn.dataset.ctlPrompt));
  });
  root.querySelectorAll("[data-ctl-leds]").forEach((btn) => {
    btn.onclick = () => setAndSave(() => (s.player_leds = btn.dataset.ctlLeds));
  });
  root.querySelectorAll("[data-ctl-backend]").forEach((btn) => {
    btn.onclick = () => {
      setAndSave(() => (s.input_backend = btn.dataset.ctlBackend));
      // What each detected pad gets depends on the backend (`Family::support`).
      if (state.ctl.detect) refreshControllerDevices();
    };
  });
  const chk = root.querySelector("#chk-ctl-nintendo");
  if (chk) chk.onchange = () => setAndSave(() => (s.nintendo_labels = chk.checked));
  const slider = (id, label, fmt, apply) => {
    const el = root.querySelector(`#${id}`);
    if (!el) return;
    el.oninput = () => {
      const l = root.querySelector(`#${label}`);
      if (l) l.textContent = fmt(Number(el.value));
    };
    el.onchange = () => setAndSave(() => apply(Number(el.value)));
  };
  slider("rng-ctl-gain", "lbl-ctl-gain", (v) => `${v > 0 ? "+" : ""}${v} dB`, (v) => (state.config.rumble_gain_db = v));
  const db = root.querySelector("#inp-ctl-db");
  if (db) {
    db.onchange = () =>
      setAndSave(() => {
        s.mapping_db = db.value.trim();
        state.ctl.dbCheck = null;
      });
  }
  const on = (id, fn) => {
    const el = root.querySelector(`#${id}`);
    if (el) el.onclick = fn;
  };
  on("btn-ctl-detect", () => refreshControllerDevices());
  on("btn-ctl-db-browse", async () => {
    try {
      const picked = await invoke("pick_file_dialog", { title: "Choose a controller mapping file", startDir: s.mapping_db || "" });
      if (picked) {
        s.mapping_db = picked;
        state.ctl.dbCheck = await invoke("controllers_db_check", { path: picked });
        await saveControllerSettings();
      }
    } catch (e) {
      addToast("fault", "Mapping file:", e);
    }
  });
  on("btn-ctl-db-check", async () => {
    try {
      state.ctl.dbCheck = await invoke("controllers_db_check", { path: s.mapping_db || "" });
    } catch (e) {
      addToast("fault", "Mapping file:", e);
    }
    render();
  });
  on("btn-ctl-reset-profile", () => applyControllerEdit({ op: "reset_profile" }));
  bindCalibrationHandlers(root);
  on("btn-ctl-listen", () => {
    if (state.ctl.listen) stopPadListen();
    else startPadListen();
    render();
  });
  const profileSel = root.querySelector("#sel-ctl-profile");
  if (profileSel) {
    profileSel.onchange = () => {
      state.ctl.profile = profileSel.value;
      state.ctl.focus = null;
      state.ctl.view = null;
      refreshControllerView();
    };
  }
  root.querySelectorAll("[data-ctl-target]").forEach((sel) => {
    sel.onchange = () => {
      state.ctl.focus = null;
      applyControllerEdit({ op: "bind", control: sel.dataset.ctlTarget, target: sel.value });
    };
  });
  root.querySelectorAll("[data-ctl-revert]").forEach((btn) => {
    btn.onclick = () => applyControllerEdit({ op: "bind", control: btn.dataset.ctlRevert, target: btn.dataset.ctlTo });
  });
  const axisEdit = (axis) => {
    const src = root.querySelector(`[data-ctl-axis="${axis}"]`);
    const inv = root.querySelector(`[data-ctl-invert="${axis}"]`);
    applyControllerEdit({ op: "set_axis", axis, source: src.value, inverted: inv.checked });
  };
  root.querySelectorAll("[data-ctl-axis]").forEach((sel) => {
    sel.onchange = () => axisEdit(sel.dataset.ctlAxis);
  });
  root.querySelectorAll("[data-ctl-invert]").forEach((chk) => {
    chk.onchange = () => axisEdit(chk.dataset.ctlInvert);
  });
  root.querySelectorAll("[data-ctl-axis-revert]").forEach((btn) => {
    btn.onclick = () =>
      applyControllerEdit({ op: "set_axis", axis: btn.dataset.ctlAxisRevert, source: btn.dataset.ctlTo, inverted: btn.dataset.ctlInv === "true" });
  });
}

function renderProblems() {
  const failing = (state.hardware.checks || []).filter((c) => !c.ok);
  return `
    <div class="page-header">
      <div>
        <h1 class="page-title">Problems</h1>
        <p class="page-subtitle">Runtime, driver, and folder readiness checks.</p>
      </div>
    </div>
    ${
      failing.length === 0
        ? `<div class="panel"><span class="status-pill status-ok"><span class="status-dot"></span>All clear</span><p class="muted" style="margin:10px 0 0;">No hardware or setup issues remain.</p></div>`
        : failing
            .map(
              (c) => `
              <div class="panel">
                <h2 class="panel-title" style="color:var(--fault);">${esc(c.label)}</h2>
                <p class="muted" style="margin:0 0 10px;">${esc(c.why)}</p>
                ${(c.steps || []).map((s, i) => `<div style="margin:4px 0;">${i + 1}. ${esc(s)}</div>`).join("")}
              </div>`
            )
            .join("")
    }
    <div class="form-row">
      <button class="btn btn-primary" id="btn-prob-recheck" type="button" ${state.busy.hardware ? "disabled" : ""}>
        ${state.busy.hardware ? "Checking..." : "Check again"}
      </button>
      <button class="btn" id="btn-prob-settings" type="button">Open Settings</button>
      <button class="btn" id="btn-copy-diag" type="button">Copy diagnostics</button>
    </div>
  `;
}

function renderSetup() {
  const stepIdx = state.view === "setup-graphics" ? 0 : state.view === "setup-folder" ? 1 : 2;
  const stepper = `
    <div class="stepper">
      <div class="brand-wordmark" style="font-size:17px;margin-right:10px;"><span>BO</span><span class="brand-x">X</span><span>ON</span></div>
      ${["1. Graphics", "2. Folder", "3. Ready"]
        .map((lbl, i) => `<div class="step-item ${i === stepIdx ? "active" : ""}">${lbl}</div>`)
        .join("")}
    </div>
  `;

  if (state.view === "setup-graphics") {
    const gpus = state.hardware.gpus || [];
    return `${stepper}
      <h1 class="page-title">Graphics adapter</h1>
      <p class="page-subtitle" style="margin-bottom:16px;">Boxon inspects your machine and selects the best Vulkan 1.3 GPU.</p>
      <div class="panel">
        ${
          gpus.length <= 1
            ? `<p>Detected GPU: <strong>${esc(gpus[0]?.name || "System Vulkan Adapter")}</strong></p>`
            : `<div class="form-grid">
                <div class="form-label">Graphics card</div>
                <select class="select" id="sel-setup-gpu">
                  <option value="" ${!state.config.gpu_selector ? "selected" : ""}>Automatic (Recommended)</option>
                  ${gpus.map((g) => `<option value="${esc(g.selector)}" ${state.config.gpu_selector === g.selector ? "selected" : ""}>${esc(g.name)} (${esc(g.kind)})</option>`).join("")}
                </select>
              </div>`
        }
        <div class="form-row" style="margin-top:16px;">
          <button class="btn" id="btn-setup-detect" type="button">Detect graphics again</button>
          <button class="btn btn-play" id="btn-setup-next1" type="button">Continue</button>
          <button class="btn" id="btn-setup-skip" type="button">Skip setup</button>
        </div>
      </div>`;
  }

  if (state.view === "setup-folder") {
    const entries = state.library.entries || [];
    return `${stepper}
      <h1 class="page-title">Choose library folder</h1>
      <p class="page-subtitle" style="margin-bottom:16px;">Choose the main folder where your games are stored.</p>
      <div class="panel">
        <div class="form-row">
          <span class="form-label">Games folder</span>
          <input class="input grow" id="inp-setup-lib" type="text" value="${esc(state.config.library_root)}">
          <button class="btn" id="btn-setup-browse" type="button">Browse...</button>
          <button class="btn" id="btn-setup-scan" type="button">Scan folder</button>
        </div>
        <p class="muted" style="margin:12px 0 0;">
          ${entries.length > 0 ? `${entries.length} playable game(s) ready.` : "Make sure each game subfolder contains MicrosoftGame.config."}
        </p>
        <div class="form-row" style="margin-top:16px;">
          <button class="btn" id="btn-setup-back2" type="button">Back</button>
          <button class="btn btn-play" id="btn-setup-next2" type="button">Continue</button>
        </div>
      </div>`;
  }

  return `${stepper}
    <h1 class="page-title">Ready to play</h1>
    <div class="panel" style="margin-top:14px;">
      ${(state.hardware.checks || [])
        .map(
          (c) => `
          <div class="list-row">
            <div class="form-row">
              <span class="status-pill ${c.ok ? "status-ok" : "status-fault"}"><span class="status-dot"></span>${c.ok ? "OK" : "Issue"}</span>
              <strong>${esc(c.label)}</strong>
            </div>
            <span class="muted">${esc(c.why)}</span>
          </div>`
        )
        .join("")}
      <div class="form-row" style="margin-top:16px;">
        <button class="btn btn-play" id="btn-setup-finish" type="button">Open Library</button>
      </div>
    </div>`;
}

function bindActionButtons(root) {
  root.querySelectorAll('[data-action="stop"]').forEach((btn) => {
    btn.onclick = () => invoke("stop_active");
  });
}

function viewTitle(view) {
  const names = {
    library: "Library",
    preparation: "Preparation",
    profiles: "Overlay & Profiles",
    saves: "Saves",
    settings: "Settings",
    problems: "Problems",
    "setup-graphics": "Setup · Graphics",
    "setup-folder": "Setup · Folder",
    "setup-ready": "Setup · Ready",
  };
  return names[view] || "Launcher";
}

function renderLogDrawer() {
  const drawer = document.getElementById("log-drawer");
  const body = document.getElementById("log-body");
  if (!drawer || !body) return;
  drawer.classList.toggle("hidden", !state.logDrawerOpen);
  const btn = document.getElementById("btn-logs");
  if (btn) btn.classList.toggle("active", state.logDrawerOpen);
  if (!state.logDrawerOpen) return;
  const nearBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 36;
  body.textContent = state.logs.length > 0 ? state.logs.join("\n") : "No session logs yet.";
  if (nearBottom || body.scrollTop === 0) {
    body.scrollTop = body.scrollHeight;
  }
}

function render() {
  // #274: a key capture or conflict prompt belongs to the Settings page. Leaving it (sidebar,
  // palette, problems link) cancels them; otherwise the next key typed anywhere would be
  // swallowed and saved as a binding.
  if (state.view !== "settings") {
    state.keys.capture = null;
    state.keys.conflict = null;
  }
  applyTheme();
  const ctxEl = document.getElementById("titlebar-context");
  if (ctxEl) ctxEl.textContent = viewTitle(state.view);
  renderSidebar();
  const container = document.getElementById("view-container");
  if (state.view === "library") container.innerHTML = renderLibrary();
  else if (state.view === "preparation") container.innerHTML = renderPreparation();
  else if (state.view === "profiles") container.innerHTML = renderProfiles();
  else if (state.view === "saves") container.innerHTML = renderSaves();
  else if (state.view === "settings") container.innerHTML = renderSettings();
  else if (state.view === "problems") container.innerHTML = renderProblems();
  else container.innerHTML = renderSetup();

  bindViewHandlers(container);
  if (state.view === "settings") {
    bindKeyboardHandlers(container);
    if (!state.keys.view && !state.keys.failed) refreshKeyView();
    bindControllerHandlers(container);
    if (!state.ctl.view && !state.ctl.failed) refreshControllerView();
    if (!state.ctl.detect && !state.ctl.detecting) refreshControllerDevices();
  } else {
    if (state.ctl.listen) stopPadListen();
    stopCalibrationLive();
  }
  bindActionButtons(container);
  renderUpdateBanner();
  renderWarmOnly();
  renderPalette();
  renderLaunchModal();
  renderLogDrawer();
}

function renderUpdateBanner() {
  const banner = document.getElementById("update-banner");
  if (!banner) return;
  const info = state.updater.info;
  const show = !state.view.startsWith("setup-") && info?.update_available && !state.updater.bannerDismissed && !state.updater.result?.applied;
  banner.classList.toggle("hidden", !show);
  if (!show) return;

  banner.innerHTML = `
    <div class="update-banner-text">
      <span class="lock-pill">Update</span>
      <strong>Boxon ${esc(info.tag_name)} is available</strong>
      <span class="muted">(installed v${esc(info.current_version)})</span>
    </div>
    <div class="update-banner-actions">
      <button class="btn btn-play btn-sm" id="btn-banner-install" type="button" ${state.launchStatus.active || state.updater.installing ? "disabled" : ""}>${state.updater.installing ? "Updating..." : "Update now"}</button>
      <button class="btn btn-sm" id="btn-banner-details" type="button">Details</button>
      <button class="btn btn-sm" id="btn-banner-skip" type="button">Skip</button>
      <button class="toast-close" id="btn-banner-dismiss" type="button" aria-label="Dismiss">&times;</button>
    </div>
  `;
  document.getElementById("btn-banner-install").onclick = () => startInstallUpdate();
  document.getElementById("btn-banner-details").onclick = () => {
    state.view = "settings";
    render();
  };
  document.getElementById("btn-banner-skip").onclick = () => skipUpdateVersion(info.tag_name);
  document.getElementById("btn-banner-dismiss").onclick = () => {
    state.updater.bannerDismissed = true;
    renderUpdateBanner();
  };
}

async function checkForUpdates(force = false) {
  if (state.updater.checking) return;
  state.updater.checking = true;
  state.updater.error = "";
  if (force) state.updater.result = null;
  if (state.view === "settings") render();
  try {
    const info = await invoke("check_for_updates", { force });
    state.updater.info = info;
    if (force) state.updater.bannerDismissed = false;
    if (force && !info.update_available) {
      addToast("ok", "Up to date:", `Boxon v${info.current_version} matches ${info.tag_name}.`);
    }
  } catch (e) {
    const msg = String(e);
    if (force) {
      state.updater.error = msg;
      addToast("fault", "Update check failed:", msg);
    }
  } finally {
    state.updater.checking = false;
    renderUpdateBanner();
    if (state.view === "settings") render();
  }
}

async function startInstallUpdate() {
  if (state.updater.installing) return;
  if (state.launchStatus.active) {
    addToast("warn", "Session active:", "Stop the running game or shader preparation before updating.");
    return;
  }
  state.updater.installing = true;
  state.updater.error = "";
  state.updater.progress = { stage: "starting", downloaded_bytes: 0, total_bytes: 0, message: "Starting verified update..." };
  renderUpdateBanner();
  if (state.view === "settings") render();
  try {
    const res = await invoke("install_update");
    state.updater.result = res;
    state.updater.progress = null;
    addToast("ok", res.applied ? "Update installed:" : "Package ready:", res.message);
    if (res.restart_required) {
      state.view = "settings";
    }
  } catch (e) {
    const msg = String(e);
    state.updater.error = msg;
    state.updater.progress = null;
    addToast("fault", "Update failed:", msg);
  } finally {
    state.updater.installing = false;
    renderUpdateBanner();
    render();
  }
}

async function skipUpdateVersion(version) {
  try {
    await invoke("skip_update_version", { version });
    if (state.config) state.config.skipped_update_version = version;
    if (state.updater.info) {
      state.updater.info.update_available = false;
      state.updater.info.skipped = Boolean(version);
    }
    addToast("info", version ? "Skipped:" : "Cleared:", version ? `Ignored update ${version}.` : "Cleared skipped update filter.");
  } catch (e) {
    addToast("fault", "Update setting failed:", e);
  }
  renderUpdateBanner();
  if (state.view === "settings") render();
}

async function openReportModal(opts = {}) {
  const m = state.reportModal;
  m.open = true;
  m.autoPrompted = Boolean(opts.autoPrompted);
  m.autoReason = opts.reason || "";
  m.kind = opts.kind || (state.launchStatus?.status?.kind === "Failed" ? "crash" : "bug");
  m.localReportId = opts.localReportId || "";
  m.submitted = null;
  m.error = "";
  m.previewOpen = false;
  m.summary = "";
  m.userNotes = "";
  await refreshReportDraft({ resetText: true });
}

async function refreshReportDraft({ resetText = false, preserveSavedKind = false } = {}) {
  const m = state.reportModal;
  m.loading = true;
  m.error = "";
  renderReportModal();
  try {
    const draft = await invoke("prepare_telemetry_report", {
      kind: preserveSavedKind && m.localReportId ? null : m.kind,
      includeVkLog: m.includeVkLog,
      includeSessionLog: m.includeSessionLog,
      localReportId: m.localReportId || null,
    });
    m.draft = draft;
    if (preserveSavedKind && draft.report?.kind) {
      m.kind = draft.report.kind;
    }
    if (resetText || !m.summary.trim()) {
      m.summary = draft.report?.summary || "";
    }
    if (resetText) {
      m.userNotes = draft.report?.user_notes || "";
    }
  } catch (e) {
    m.error = String(e);
  } finally {
    m.loading = false;
    renderReportModal();
  }
}

function renderReportModal() {
  const backdrop = document.getElementById("report-modal-backdrop");
  const modal = document.getElementById("report-modal");
  if (!backdrop || !modal) return;
  const m = state.reportModal;
  if (!m.open) {
    backdrop.classList.add("hidden");
    return;
  }
  backdrop.classList.remove("hidden");
  const draft = m.draft;
  const locals = draft?.local_reports || [];
  const prettyBytes = draft?.pretty_json ? new Blob([draft.pretty_json]).size : 0;
  const ghUrl = m.submitted?.github_issue_url || draft?.github_issue_url || "https://github.com/CaullenOmdahl/Boxon/issues/new";

  modal.innerHTML = `
    <div class="report-modal-head">
      <div>
        <h2 class="launch-modal-title">${m.autoPrompted ? "Session ended with an error — review report" : "Send crash or session report"}</h2>
        <div class="launch-modal-sub">Opt-in only. Paths, usernames, and title names are redacted locally before you send or export.</div>
      </div>
      <button class="toast-close" id="btn-report-x" type="button" aria-label="Close" ${m.submitting ? "disabled" : ""}>&times;</button>
    </div>

    ${m.autoPrompted && m.autoReason ? `<div class="report-crash-callout"><strong>Detected failure:</strong> ${esc(m.autoReason)}</div>` : ""}
    ${m.error ? `<div class="report-crash-callout">${esc(m.error)}</div>` : ""}

    <div class="form-grid" style="grid-template-columns:150px 1fr;">
      <div class="form-label">Source session</div>
      <select class="select" id="sel-report-local" ${m.loading || m.submitting ? "disabled" : ""}>
        <option value="" ${!m.localReportId ? "selected" : ""}>Current launcher state &amp; live logs</option>
        ${locals
          .map(
            (r) => `<option value="${esc(r.local_id)}" ${m.localReportId === r.local_id ? "selected" : ""}>${esc(r.created_at)} · ${esc(r.kind)} (${esc(r.exit_kind)}) — ${esc(r.summary.slice(0, 46))}</option>`
          )
          .join("")}
      </select>

      <div class="form-label">Report category</div>
      <select class="select" id="sel-report-kind" ${m.submitting ? "disabled" : ""}>
        ${[
          ["crash", "Crash / Launch failure"],
          ["bug", "Visual / Audio / Gameplay bug"],
          ["perf", "Performance / Stutter"],
          ["compat", "Compatibility"],
          ["session", "Clean session benchmark"],
        ]
          .map(([v, l]) => `<option value="${v}" ${m.kind === v ? "selected" : ""}>${l}</option>`)
          .join("")}
      </select>

      <div class="form-label">Summary</div>
      <input class="input grow" id="inp-report-summary" type="text" value="${esc(m.summary)}" placeholder="Short description of the issue" ${m.submitting ? "disabled" : ""}>

      <div class="form-label">Reproduction notes</div>
      <textarea class="input report-textarea" id="inp-report-notes" placeholder="Optional steps to reproduce or what changed right before it happened..." ${m.submitting ? "disabled" : ""}>${esc(m.userNotes)}</textarea>

      <div class="form-label">Log attachments</div>
      <div class="form-row">
        <label class="form-row" style="cursor:pointer;">
          <input id="chk-report-vklog" type="checkbox" ${m.includeVkLog ? "checked" : ""} ${m.submitting ? "disabled" : ""}>
          <span>Redacted vk.log tail</span>
        </label>
        <label class="form-row" style="cursor:pointer;">
          <input id="chk-report-sesslog" type="checkbox" ${m.includeSessionLog ? "checked" : ""} ${m.submitting ? "disabled" : ""}>
          <span>Redacted session log</span>
        </label>
      </div>
    </div>

    ${
      draft
        ? `<details class="report-preview-box" id="det-report-preview" ${m.previewOpen ? "open" : ""}>
             <summary>Inspect exact redacted JSON payload (${(prettyBytes / 1024).toFixed(1)} KiB)</summary>
             <pre class="report-preview">${esc(draft.pretty_json)}</pre>
           </details>`
        : `<div class="muted" style="margin-top:12px;font-size:12.5px;">Preparing redacted report preview...</div>`
    }

    ${
      m.submitted
        ? `<div class="report-success-callout">
             <div class="form-row" style="justify-content:space-between;">
               <span><strong>Report sent!</strong> Reference ID: <code class="mono">${esc(m.submitted.report_id)}</code></span>
               <button class="btn btn-sm" id="btn-report-copy-id" type="button">Copy ID</button>
             </div>
             <div class="muted" style="font-size:12px;margin-top:4px;">You can attach this Report ID to a GitHub issue below.</div>
           </div>`
        : ""
    }

    <div class="launch-modal-actions">
      <button class="btn" id="btn-report-close" type="button" ${m.submitting ? "disabled" : ""}>Close</button>
      <button class="btn" id="btn-report-export" type="button" ${m.loading || m.exporting || m.submitting ? "disabled" : ""}>${m.exporting ? "Exporting..." : "Export .tar.gz..."}</button>
      <button class="btn" id="btn-report-github" type="button" ${m.loading ? "disabled" : ""}>Open GitHub Issue</button>
      <button class="btn btn-play" id="btn-report-send" type="button" ${m.loading || m.submitting ? "disabled" : ""}>${m.submitting ? "Sending..." : m.submitted ? "Send again" : "Send Report"}</button>
    </div>
  `;

  const closeModal = () => {
    if (m.submitting) return;
    m.open = false;
    renderReportModal();
  };
  modal.querySelector("#btn-report-x").onclick = closeModal;
  modal.querySelector("#btn-report-close").onclick = closeModal;

  const selLocal = modal.querySelector("#sel-report-local");
  if (selLocal) {
    selLocal.onchange = () => {
      m.localReportId = selLocal.value;
      m.submitted = null;
      refreshReportDraft({ resetText: true, preserveSavedKind: Boolean(selLocal.value) });
    };
  }
  const selKind = modal.querySelector("#sel-report-kind");
  if (selKind) {
    selKind.onchange = () => {
      m.kind = selKind.value;
      refreshReportDraft({ resetText: false });
    };
  }
  const inpSum = modal.querySelector("#inp-report-summary");
  if (inpSum) inpSum.oninput = () => { m.summary = inpSum.value; };
  const inpNotes = modal.querySelector("#inp-report-notes");
  if (inpNotes) inpNotes.oninput = () => { m.userNotes = inpNotes.value; };
  const chkVk = modal.querySelector("#chk-report-vklog");
  if (chkVk) {
    chkVk.onchange = () => {
      m.includeVkLog = chkVk.checked;
      refreshReportDraft({ resetText: false });
    };
  }
  const chkSess = modal.querySelector("#chk-report-sesslog");
  if (chkSess) {
    chkSess.onchange = () => {
      m.includeSessionLog = chkSess.checked;
      refreshReportDraft({ resetText: false });
    };
  }
  const det = modal.querySelector("#det-report-preview");
  if (det) {
    det.ontoggle = () => { m.previewOpen = det.open; };
  }
  const copyBtn = modal.querySelector("#btn-report-copy-id");
  if (copyBtn && m.submitted) {
    copyBtn.onclick = async () => {
      await navigator.clipboard.writeText(m.submitted.report_id);
      addToast("ok", "Copied:", `Report ID ${m.submitted.report_id} copied.`);
    };
  }
  modal.querySelector("#btn-report-github").onclick = async () => {
    try {
      let url = m.submitted?.github_issue_url;
      if (!url) {
        const fresh = await invoke("prepare_telemetry_report", {
          kind: m.kind,
          summary: m.summary,
          userNotes: m.userNotes,
          includeVkLog: m.includeVkLog,
          includeSessionLog: m.includeSessionLog,
          localReportId: m.localReportId || null,
        });
        url = fresh?.github_issue_url || ghUrl;
      }
      await invoke("open_url", { url });
    } catch (e) {
      addToast("fault", "Open URL failed:", e);
    }
  };
  modal.querySelector("#btn-report-export").onclick = async () => {
    const picked = await invoke("pick_directory", { title: "Choose Report Bundle Export Folder", startDir: state.config?.data_dir || "" });
    if (!picked) return;
    m.exporting = true;
    m.error = "";
    renderReportModal();
    try {
      const res = await invoke("export_telemetry_bundle", {
        kind: m.kind,
        summary: m.summary,
        userNotes: m.userNotes,
        includeVkLog: m.includeVkLog,
        includeSessionLog: m.includeSessionLog,
        localReportId: m.localReportId || null,
        destDir: picked,
      });
      addToast("ok", "Exported bundle:", `${res.path} (${(res.bytes / 1024).toFixed(1)} KiB)`);
    } catch (e) {
      m.error = String(e);
      addToast("fault", "Export failed:", e);
    } finally {
      m.exporting = false;
      renderReportModal();
    }
  };
  modal.querySelector("#btn-report-send").onclick = async () => {
    m.submitting = true;
    m.error = "";
    renderReportModal();
    try {
      const res = await invoke("submit_telemetry_report", {
        kind: m.kind,
        summary: m.summary,
        userNotes: m.userNotes,
        includeVkLog: m.includeVkLog,
        includeSessionLog: m.includeSessionLog,
        localReportId: m.localReportId || null,
      });
      m.submitted = res;
      addToast("ok", "Report sent:", `Reference ID ${res.report_id}`);
    } catch (e) {
      m.error = String(e);
      addToast("fault", "Send failed:", e);
    } finally {
      m.submitting = false;
      renderReportModal();
    }
  };
}

function openLaunchPrompt(titleId) {
  if (state.launchStatus.active) return;
  state.launchModal = { open: true, titleId, phase: "ask" };
  renderLaunchModal();
}

function renderLaunchModal() {
  const backdrop = document.getElementById("launch-modal-backdrop");
  const modal = document.getElementById("launch-modal");
  if (!backdrop || !modal) return;
  if (!state.launchModal.open) {
    backdrop.classList.add("hidden");
    return;
  }
  const entry = state.library.entries.find((e) => e.title_id === state.launchModal.titleId) || selectedEntry();
  if (!entry) {
    state.launchModal.open = false;
    backdrop.classList.add("hidden");
    return;
  }
  backdrop.classList.remove("hidden");

  const coverUrl = state.artUrls.get(`${entry.title_id}:cover`) || "";
  const thumbHtml = coverUrl
    ? `<img class="card-thumb" src="${coverUrl}" alt="" style="width:48px;height:48px;">`
    : `<div class="card-thumb-fallback" style="width:48px;height:48px;">${esc(entry.display_name.slice(0, 2).toUpperCase())}</div>`;

  if (state.launchModal.phase === "ask") {
    modal.innerHTML = `
      <div class="launch-modal-head">
        ${thumbHtml}
        <div>
          <h2 class="launch-modal-title">${esc(entry.display_name)}</h2>
          <div class="launch-modal-sub">Pre-launch shader &amp; pipeline preparation</div>
        </div>
      </div>
      <p class="launch-modal-body">
        Would you like to prepare shaders and GPU pipelines before launching? Pre-building reduces in-game stutter and speeds up startup.
      </p>
      <div class="launch-modal-actions">
        <button class="btn" id="btn-lm-cancel" type="button">Cancel</button>
        <button class="btn" id="btn-lm-skip" type="button">Skip &amp; Play now</button>
        <button class="btn btn-play" id="btn-lm-prepare" type="button">Prepare &amp; Play</button>
      </div>
    `;
    modal.querySelector("#btn-lm-cancel").onclick = () => {
      state.launchModal.open = false;
      renderLaunchModal();
    };
    modal.querySelector("#btn-lm-skip").onclick = async () => {
      state.launchModal.open = false;
      renderLaunchModal();
      if (state.config?.launch_mode === "diagnostic") {
        state.logDrawerOpen = true;
        renderLogDrawer();
      }
      try {
        if (state.config) {
          state.hardware = await invoke("save_config", { cfg: state.config });
        }
        await invoke("launch_title", { titleId: entry.title_id, warmFirst: false });
      } catch (err) {
        addToast("fault", "Launch failed:", err);
      }
    };
    modal.querySelector("#btn-lm-prepare").onclick = async () => {
      state.launchModal.phase = "warming";
      renderLaunchModal();
      renderWarmOnly();
      if (state.config?.launch_mode === "diagnostic") {
        state.logDrawerOpen = true;
        renderLogDrawer();
      }
      try {
        if (state.config) {
          state.hardware = await invoke("save_config", { cfg: state.config });
        }
        await invoke("launch_title", { titleId: entry.title_id, warmFirst: true });
      } catch (err) {
        state.launchModal.open = false;
        renderLaunchModal();
        addToast("fault", "Launch failed:", err);
      }
    };
  } else {
    modal.innerHTML = `
      <div class="launch-modal-head">
        ${thumbHtml}
        <div>
          <h2 class="launch-modal-title">Launching ${esc(entry.display_name)}</h2>
          <div class="launch-modal-sub">Processing shaders &amp; GPU pipelines...</div>
        </div>
      </div>
      <div id="launch-modal-warm-slot">${buildWarmCardHtml(false)}</div>
      <div class="launch-modal-actions">
        <button class="btn btn-danger" id="btn-lm-abort" type="button">Cancel</button>
        <button class="btn btn-primary" id="btn-lm-skip-now" type="button">Skip &amp; Launch</button>
      </div>
    `;
    modal.querySelector("#btn-lm-skip-now").onclick = () => invoke("skip_warm_to_launch");
    modal.querySelector("#btn-lm-abort").onclick = () => invoke("stop_active");
  }
}

function bindViewHandlers(root) {
  const on = (id, fn) => {
    const el = root.querySelector(`#${id}`);
    if (el) el.onclick = fn;
  };

  on("btn-scan-lib", async () => {
    state.busy.library = true;
    render();
    try {
      state.library = await invoke("rescan_library", { root: state.config.library_root });
      state.hardware = await invoke("refresh_hardware");
      if (!selectedEntry() && state.library.entries.length > 0) {
        await selectTitle(state.library.entries[0].title_id);
      }
      addToast("ok", "Scan complete:", `${state.library.entries.length} game(s) found.`);
    } catch (e) {
      addToast("fault", "Scan failed:", e);
    } finally {
      state.busy.library = false;
      render();
    }
  });

  on("btn-change-lib", async () => {
    const picked = await invoke("pick_directory", { title: "Choose Library Folder", startDir: state.config.library_root });
    if (picked) {
      state.config.library_root = picked;
      state.library = await invoke("rescan_library", { root: picked });
      state.hardware = await invoke("refresh_hardware");
      if (state.library.entries.length > 0) await selectTitle(state.library.entries[0].title_id);
      else render();
    }
  });

  on("btn-open-lib", () => invoke("open_folder", { path: state.config.library_root }).catch((e) => addToast("fault", "Open folder failed:", e)));
  on("btn-empty-choose", () => {
    state.view = "setup-folder";
    render();
  });

  on("btn-play", () => {
    const e = selectedEntry();
    if (e) openLaunchPrompt(e.title_id);
  });
  on("btn-hero-prepare", () => {
    const e = selectedEntry();
    if (!e) return;
    state.view = "preparation";
    render();
    invoke("warm_title", { titleId: e.title_id }).catch((err) => addToast("fault", "Preparation failed:", err));
  });
  on("btn-hero-folder", () => {
    const e = selectedEntry();
    if (e) invoke("open_folder", { path: e.root_dir }).catch((err) => addToast("fault", "Open folder failed:", err));
  });

  root.querySelectorAll("[data-select-title]").forEach((btn) => {
    btn.onclick = () => selectTitle(btn.dataset.selectTitle);
  });

  // Preparation
  on("btn-open-cache", () => invoke("open_folder", { path: state.resolvedCacheDir }).catch((e) => addToast("fault", "Open folder failed:", e)));
  on("btn-warm-now", () => {
    const e = selectedEntry();
    if (e) invoke("warm_title", { titleId: e.title_id }).catch((err) => addToast("fault", "Preparation failed:", err));
  });
  on("btn-clear-ask", () => { state.confirmClearCache = true; render(); });
  on("btn-clear-cancel", () => { state.confirmClearCache = false; render(); });
  on("btn-clear-confirm", async () => {
    try {
      const res = await invoke("clear_shader_cache");
      addToast(res.files === 0 ? "info" : "ok", res.files === 0 ? "Already clear:" : "Cache cleared:", `Removed ${res.files} file(s) (${fmtBytes(res.bytes)}).`);
    } catch (e) {
      addToast("fault", "Clear failed:", e);
    } finally {
      state.confirmClearCache = false;
      render();
    }
  });

  // Overlay & Profiles
  const LOCKED_PROFILES = {
    "series-s": { label: "Series S", console_profile: "series-s", output_resolution: "1920x1080", render_scale_auto: false, render_scale: 0.67, rt_enabled: true, quad_sample_fades: true, trigger_haptics: "medium", controller_lightbar: "dynamic", xdsp_reverb: true, present_filter: "scale", present_mode: "mailbox", shadow_scale: "native", mip_drop: 0, streaming_budget_mb: 0, sharpen: 0, aniso: "off", upscaler: "auto", vrs_mode: "native", hdr_mode: "auto", hdr_peak_nits: 1000 },
    "series-x": { label: "Series X", console_profile: "series-x", output_resolution: "3840x2160", render_scale_auto: false, render_scale: 0.67, rt_enabled: true, quad_sample_fades: true, trigger_haptics: "medium", controller_lightbar: "dynamic", xdsp_reverb: true, present_filter: "scale", present_mode: "mailbox", shadow_scale: "native", mip_drop: 0, streaming_budget_mb: 0, sharpen: 0, aniso: "off", upscaler: "auto", vrs_mode: "native", hdr_mode: "auto", hdr_peak_nits: 1000 },
  };
  root.querySelectorAll("[data-ov-profile-mode]").forEach((btn) => {
    btn.onclick = async () => {
      const mode = btn.dataset.ovProfileMode;
      state.overlayProfileMode = mode;
      const p = LOCKED_PROFILES[mode];
      if (!p) {
        if (!(state.profile?.doc && state.profile.doc.schema_version) && state.config.upscaler === "fsr") {
          state.config.upscaler = "auto";
        }
        render();
        return;
      }
      state.config.console_profile = p.console_profile;
      state.config.output_resolution = p.output_resolution;
      state.config.render_scale_auto = false;
      state.config.render_scale = p.render_scale;
      state.config.fps_title_native = true;
      state.config.rt_enabled = p.rt_enabled;
      state.config.quad_sample_fades = p.quad_sample_fades;
      state.config.trigger_haptics = p.trigger_haptics;
      state.config.controller_lightbar = p.controller_lightbar;
      state.config.xdsp_reverb = p.xdsp_reverb;
      state.config.present_filter = p.present_filter;
      state.config.present_mode = p.present_mode;
      state.config.shadow_scale = p.shadow_scale;
      state.config.mip_drop = p.mip_drop;
      state.config.streaming_budget_mb = p.streaming_budget_mb;
      state.config.sharpen = p.sharpen;
      state.config.aniso = p.aniso;
      state.config.upscaler = p.upscaler;
      state.config.vrs_mode = p.vrs_mode;
      state.config.hdr_mode = p.hdr_mode;
      state.config.hdr_peak_nits = p.hdr_peak_nits;
      try {
        state.hardware = await invoke("save_config", { cfg: state.config });
        render();
        addToast("ok", `${p.label} profile:`, "Locked and saved to overlay.conf and launch settings.");
      } catch (e) {
        render();
        addToast("fault", "Profile save failed:", e);
      }
    };
  });
  root.querySelectorAll("[data-ov-console]").forEach((btn) => {
    btn.onclick = () => {
      state.config.console_profile = btn.dataset.ovConsole;
      state.config.output_resolution = btn.dataset.ovConsole === "series-s" ? "1920x1080" : "3840x2160";
      render();
    };
  });
  root.querySelectorAll("[data-ov-mode]").forEach((btn) => {
    btn.onclick = () => { state.config.launch_mode = btn.dataset.ovMode; render(); };
  });
  root.querySelectorAll("[data-ov-upscaler]").forEach((btn) => {
    btn.onclick = () => {
      const hasProfile = !!(state.profile?.doc && state.profile.doc.schema_version);
      if (btn.dataset.ovUpscaler === "fsr" && !hasProfile) return;
      if (btn.disabled) return;
      state.config.upscaler = btn.dataset.ovUpscaler;
      if (state.config.upscaler === "fsr" && Number(state.config.render_scale ?? 0.67) < 0.67) {
        state.config.render_scale = 0.67;
      }
      render();
    };
  });
  const ovScaleInp = root.querySelector("#inp-ov-scale-global");
  if (ovScaleInp) {
    ovScaleInp.oninput = () => {
      const val = Number(ovScaleInp.value);
      state.config.render_scale_auto = false;
      state.config.render_scale = val;
      const lbl = root.querySelector("#lbl-ov-scale-global");
      if (lbl) lbl.textContent = `${Math.round(val * 100)}% (${val.toFixed(2)}x)`;
    };
    // Re-render on release so the present-scaler gating tracks the 100% threshold.
    ovScaleInp.onchange = () => render();
  }
  root.querySelectorAll("[data-ov-fps-preset]").forEach((btn) => {
    btn.onclick = () => {
      const preset = btn.dataset.ovFpsPreset;
      if (preset === "native") {
        state.config.fps_title_native = true;
      } else {
        state.config.fps_title_native = false;
        state.config.fps_limit = Math.max(0, Math.min(240, Number(preset)));
      }
      render();
    };
  });
  const ovFpsInp = root.querySelector("#inp-ov-fps-limit");
  if (ovFpsInp) {
    ovFpsInp.onchange = () => {
      state.config.fps_title_native = false;
      state.config.fps_limit = Math.max(0, Math.min(240, Number(ovFpsInp.value || 0)));
      render();
    };
    ovFpsInp.oninput = () => {
      state.config.fps_title_native = false;
      state.config.fps_limit = Math.max(0, Math.min(240, Number(ovFpsInp.value || 0)));
    };
  }
  root.querySelectorAll("[data-ov-hud]").forEach((btn) => {
    btn.onclick = () => { state.config.mini_hud = btn.dataset.ovHud; render(); };
  });
  root.querySelectorAll("[data-ov-present]").forEach((btn) => {
    btn.onclick = () => { state.config.present_mode = btn.dataset.ovPresent; render(); };
  });
  root.querySelectorAll("[data-ov-window]").forEach((btn) => {
    btn.onclick = () => { state.config.window_mode = btn.dataset.ovWindow; render(); };
  });
  root.querySelectorAll("[data-ov-aniso]").forEach((btn) => {
    btn.onclick = () => { state.config.aniso = btn.dataset.ovAniso; render(); };
  });
  root.querySelectorAll("[data-ov-refresh]").forEach((btn) => {
    btn.onclick = () => { state.config.refresh_mb = Number(btn.dataset.ovRefresh); render(); };
  });
  root.querySelectorAll("[data-ov-mip-drop]").forEach((btn) => {
    btn.onclick = () => { state.config.mip_drop = Number(btn.dataset.ovMipDrop); render(); };
  });
  root.querySelectorAll("[data-ov-budget]").forEach((btn) => {
    btn.onclick = () => { state.config.streaming_budget_mb = Number(btn.dataset.ovBudget); render(); };
  });
  root.querySelectorAll("[data-ov-shadow]").forEach((btn) => {
    btn.onclick = () => { state.config.shadow_scale = btn.dataset.ovShadow; render(); };
  });
  root.querySelectorAll("[data-ov-vrs]").forEach((btn) => {
    btn.onclick = () => {
      if (btn.disabled) return;
      state.config.vrs_mode = btn.dataset.ovVrs === "off" ? "off" : "native";
      render();
    };
  });
  root.querySelectorAll("[data-ov-hdr]").forEach((btn) => {
    btn.onclick = () => {
      if (btn.disabled) return;
      const v = btn.dataset.ovHdr;
      state.config.hdr_mode = v === "hdr10" || v === "sdr" ? v : "auto";
      render();
    };
  });
  const hdrPeakInp = root.querySelector("#inp-hdr-peak");
  if (hdrPeakInp) {
    hdrPeakInp.oninput = () => {
      state.config.hdr_peak_nits = Number(hdrPeakInp.value);
      const lbl = root.querySelector("#lbl-hdr-peak");
      if (lbl) lbl.textContent = `${state.config.hdr_peak_nits} nits`;
    };
  }
  root.querySelectorAll("[data-ov-present-filter]").forEach((btn) => {
    btn.onclick = () => {
      if (btn.disabled) return;
      state.config.present_filter = btn.dataset.ovPresentFilter === "blit" ? "blit" : "scale";
      render();
    };
  });
  root.querySelectorAll("[data-ov-quad]").forEach((btn) => {
    btn.onclick = () => { state.config.quad_sample_fades = btn.dataset.ovQuad === "on"; render(); };
  });
  root.querySelectorAll("[data-ov-trigger-haptics]").forEach((btn) => {
    btn.onclick = () => { state.config.trigger_haptics = btn.dataset.ovTriggerHaptics; render(); };
  });
  root.querySelectorAll("[data-ov-lightbar]").forEach((btn) => {
    btn.onclick = () => { state.config.controller_lightbar = btn.dataset.ovLightbar; render(); };
  });
  root.querySelectorAll("[data-ov-xdsp]").forEach((btn) => {
    btn.onclick = () => {
      if (btn.disabled) return;
      state.config.xdsp_reverb = btn.dataset.ovXdsp === "on";
      render();
    };
  });
  root.querySelectorAll("[data-ov-rt]").forEach((btn) => {
    btn.onclick = () => { state.config.rt_enabled = btn.dataset.ovRt === "on"; render(); };
  });
  const chkShaderOv = root.querySelector("#chk-shader-overlay");
  if (chkShaderOv) chkShaderOv.onchange = () => { state.config.shader_overlay = chkShaderOv.checked; };
  const chkDiagLog = root.querySelector("#chk-diag-log");
  if (chkDiagLog) chkDiagLog.onchange = () => { state.config.diagnostic_log = chkDiagLog.checked; };
  const chkGamescope = root.querySelector("#chk-gamescope");
  if (chkGamescope) chkGamescope.onchange = () => { state.config.use_gamescope = chkGamescope.checked; };
  const selRes = root.querySelector("#sel-output-res");
  if (selRes) selRes.onchange = () => { state.config.output_resolution = selRes.value; };
  const sharpenInp = root.querySelector("#inp-sharpen");
  if (sharpenInp) {
    sharpenInp.oninput = () => {
      state.config.sharpen = Number(sharpenInp.value);
      const lbl = root.querySelector("#lbl-sharpen");
      if (lbl) lbl.textContent = state.config.sharpen <= 0.05 ? "Off" : state.config.sharpen.toFixed(1);
    };
  }
  on("btn-open-diag-log", () => invoke("open_diagnostic_log").catch((e) => addToast("fault", "Open log failed:", e)));
  on("btn-open-diag-callout", () => invoke("open_diagnostic_log").catch((e) => addToast("fault", "Open log failed:", e)));
  on("btn-diag-capture", async () => {
    try {
      const msg = await invoke("trigger_diagnostic_capture");
      addToast("ok", "Capture armed:", msg);
    } catch (e) {
      addToast("fault", "Capture failed:", e);
    }
  });
  on("btn-toggle-logs-inline", () => {
    state.logDrawerOpen = !state.logDrawerOpen;
    renderLogDrawer();
    render();
  });
  on("btn-save-overlay", async () => {
    try {
      if (!(state.profile?.doc && state.profile.doc.schema_version) && state.config.upscaler === "fsr") {
        state.config.upscaler = "auto";
      }
      state.hardware = await invoke("save_config", { cfg: state.config });
      addToast("ok", "Overlay applied:", "Updated ~/.config/boxon/overlay.conf and launch settings.");
      render();
    } catch (e) {
      addToast("fault", "Save failed:", e);
    }
  });
  on("btn-auto-tune", async () => {
    try {
      const report = await invoke("auto_tune_system");
      state.config = report.config;
      state.autoTuneReport = report;
      state.overlayProfileMode = inferOverlayProfileMode(state.config);
      addToast("ok", "Auto-tuned:", `Applied recommended settings for ${report.profile.gpu_name}.`);
      render();
    } catch (e) {
      addToast("fault", "Auto-tune failed:", e);
    }
  });

  // Per-game overrides (#321)
  on("btn-title-ov-save", async () => {
    const cur = selectedEntry();
    if (!cur) return;
    const fps = root.querySelector("#inp-title-ov-fps")?.value ?? "";
    const scale = root.querySelector("#inp-title-ov-scale")?.value ?? "";
    try {
      state.titleOverride = await invoke("save_title_override_cmd", {
        titleId: cur.title_id,
        fps,
        scale,
      });
      addToast("ok", "Per-game overrides saved:", `Updated overrides for ${cur.display_name}.`);
      render();
    } catch (e) {
      addToast("fault", "Override save failed:", e);
    }
  });
  on("btn-title-ov-reset", async () => {
    const cur = selectedEntry();
    if (!cur) return;
    try {
      state.titleOverride = await invoke("reset_title_override_cmd", { titleId: cur.title_id });
      addToast("ok", "Overrides reset:", `${cur.display_name} now inherits global settings.`);
      render();
    } catch (e) {
      addToast("fault", "Reset failed:", e);
    }
  });

  // Profiles
  on("btn-profile-browse", async () => {
    const p = await invoke("pick_file_dialog", { title: "Choose Profile File", startDir: state.profile.path });
    if (p) { state.profile.path = p; render(); }
  });
  on("btn-profile-load", async () => {
    const inp = root.querySelector("#inp-profile-path");
    if (inp) state.profile.path = inp.value;
    try {
      state.profile.doc = await invoke("load_profile", { path: state.profile.path });
      state.profile.feedback = "Loaded profile file.";
    } catch (e) {
      state.profile.feedback = `Load error: ${e}`;
    }
    render();
  });
  on("btn-profile-save", async () => {
    if (!state.profile.doc) return;
    const fpsEl = root.querySelector("#inp-profile-fps");
    if (fpsEl) state.profile.doc.default_fps = Number(fpsEl.value || 0);
    root.querySelectorAll(".profile-field").forEach((inp) => {
      const idx = Number(inp.dataset.idx);
      if (state.profile.doc.fields[idx]) state.profile.doc.fields[idx].value = inp.value;
    });
    try {
      await invoke("save_profile", { path: state.profile.path, doc: state.profile.doc });
      state.profile.feedback = "Saved profile file.";
    } catch (e) {
      state.profile.feedback = `Save error: ${e}`;
    }
    render();
  });

  // Saves
  const syncSavesInputs = () => {
    state.saves.root = root.querySelector("#inp-save-root")?.value ?? state.saves.root;
    state.saves.backupDir = root.querySelector("#inp-backup-dir")?.value ?? state.saves.backupDir;
    state.saves.importSrc = root.querySelector("#inp-import-src")?.value ?? state.saves.importSrc;
    state.saves.importSlot = root.querySelector("#inp-import-slot")?.value ?? state.saves.importSlot;
  };
  on("btn-save-root-browse", async () => {
    syncSavesInputs();
    const p = await invoke("pick_directory", { title: "Choose Saves Folder", startDir: state.saves.root });
    if (p) { state.saves.root = p; render(); }
  });
  on("btn-save-root-open", () => { syncSavesInputs(); invoke("open_folder", { path: state.saves.root }).catch((e) => addToast("fault", "Open folder failed:", e)); });
  on("btn-save-refresh", async () => {
    syncSavesInputs();
    try {
      state.saves.containers = await invoke("list_saves", { root: state.saves.root });
      addToast("ok", "Saves:", `Found ${state.saves.containers.length} save slot(s).`);
      render();
    } catch (e) {
      addToast("fault", "Save scan error:", e);
    }
  });
  on("btn-backup-browse", async () => {
    syncSavesInputs();
    const p = await invoke("pick_directory", { title: "Choose Backup Folder", startDir: state.saves.backupDir });
    if (p) { state.saves.backupDir = p; render(); }
  });
  on("btn-backup-open", () => { syncSavesInputs(); invoke("open_folder", { path: state.saves.backupDir }).catch((e) => addToast("fault", "Open folder failed:", e)); });
  on("btn-backup-all", async () => {
    syncSavesInputs();
    if (!state.saves.backupDir.trim()) {
      addToast("warn", "Backup folder needed:", "Choose a Backup / Export folder above first.");
      return;
    }
    try {
      const n = await invoke("backup_saves", { root: state.saves.root, backupDir: state.saves.backupDir });
      addToast("ok", "Backup:", `Backed up ${n} file(s).`);
    } catch (e) {
      addToast("fault", "Backup failed:", e);
    }
  });
  on("btn-import-browse", async () => {
    syncSavesInputs();
    const p = await invoke("pick_file_dialog", { title: "Choose Save File to Import", startDir: state.saves.importSrc });
    if (p) { state.saves.importSrc = p; render(); }
  });
  on("btn-import-run", async () => {
    syncSavesInputs();
    try {
      const msg = await invoke("import_save", { root: state.saves.root, slot: state.saves.importSlot, src: state.saves.importSrc });
      addToast("ok", "Imported:", msg);
    } catch (e) {
      addToast("fault", "Import failed:", e);
    }
  });
  root.querySelectorAll(".export-save-btn").forEach((btn) => {
    btn.onclick = async () => {
      syncSavesInputs();
      if (!state.saves.backupDir.trim()) {
        addToast("warn", "Export folder needed:", "Choose a Backup / Export folder above first.");
        return;
      }
      try {
        const count = await invoke("export_save", { root: state.saves.root, name: btn.dataset.saveName, backupDir: state.saves.backupDir });
        addToast("ok", "Exported:", `${btn.dataset.saveName} (${count} file(s)).`);
      } catch (e) {
        addToast("fault", "Export failed:", e);
      }
    };
  });

  // Settings
  root.querySelectorAll("[data-set-theme]").forEach((btn) => {
    btn.onclick = async () => {
      state.config.dark_theme = btn.dataset.setTheme === "dark";
      applyTheme();
      state.hardware = await invoke("save_config", { cfg: state.config });
      render();
    };
  });
  const chkDev = root.querySelector("#chk-dev");
  if (chkDev) {
    chkDev.onchange = () => { syncSettingsFields(); state.config.developer_mode = chkDev.checked; render(); };
  }
  const selGpu = root.querySelector("#sel-gpu");
  const inpGpuRaw = root.querySelector("#inp-gpu-raw");
  if (selGpu) {
    selGpu.onchange = () => {
      state.config.gpu_selector = selGpu.value;
      if (inpGpuRaw) inpGpuRaw.value = selGpu.value;
    };
  }
  if (inpGpuRaw) {
    inpGpuRaw.oninput = () => {
      state.config.gpu_selector = inpGpuRaw.value;
    };
  }
  const syncSettingsFields = () => {
    const gpuSel = root.querySelector("#sel-gpu");
    const gpuRaw = root.querySelector("#inp-gpu-raw");
    if (gpuRaw && (!gpuSel || gpuRaw.value !== state.config.gpu_selector)) {
      state.config.gpu_selector = gpuRaw.value;
    } else if (gpuSel) {
      state.config.gpu_selector = gpuSel.value;
    }
    const dd = root.querySelector("#inp-data-dir");
    if (dd) state.config.data_dir = dd.value;
    const cd = root.querySelector("#inp-cache-dir");
    if (cd) state.config.cache_dir = cd.value;
    const rt = root.querySelector("#inp-runtime-path");
    if (rt) state.config.runtime_path = rt.value;
    const wp = root.querySelector("#inp-wine-path");
    if (wp) state.config.wine_path = wp.value;
    const tep = root.querySelector("#inp-telemetry-endpoint");
    if (tep) state.config.telemetry_endpoint = tep.value.trim();
  };
  on("btn-data-browse", async () => {
    syncSettingsFields();
    const p = await invoke("pick_directory", { title: "Choose Saves Folder", startDir: state.config.data_dir });
    if (p) { state.config.data_dir = p; render(); }
  });
  on("btn-data-open", () => { syncSettingsFields(); invoke("open_folder", { path: state.config.data_dir }).catch((e) => addToast("fault", "Open folder failed:", e)); });
  on("btn-cache-browse", async () => {
    syncSettingsFields();
    const p = await invoke("pick_directory", { title: "Choose Shader Cache Folder", startDir: state.config.cache_dir || state.resolvedCacheDir });
    if (p) { state.config.cache_dir = p; render(); }
  });
  on("btn-cache-open", () => { syncSettingsFields(); invoke("open_folder", { path: state.config.cache_dir || state.resolvedCacheDir }).catch((e) => addToast("fault", "Open folder failed:", e)); });
  on("btn-runtime-browse", async () => {
    syncSettingsFields();
    const p = await invoke("pick_file_dialog", { title: "Choose Boxon Executable", startDir: state.config.runtime_path });
    if (p) { state.config.runtime_path = p; render(); }
  });
  on("btn-wine-browse", async () => {
    syncSettingsFields();
    const p = await invoke("pick_file_dialog", { title: "Choose Wine or Proton Runner", startDir: state.config.wine_path });
    if (p) { state.config.wine_path = p; render(); }
  });
  on("btn-save-settings", async () => {
    syncSettingsFields();
    try {
      state.hardware = await invoke("save_config", { cfg: state.config });
      addToast("ok", "Saved:", "Global settings updated.");
      render();
    } catch (e) {
      addToast("fault", "Save failed:", e);
    }
  });
  on("btn-copy-diag", async () => {
    const report = await invoke("build_diagnostics");
    await navigator.clipboard.writeText(report);
    addToast("ok", "Copied:", "Diagnostics copied to clipboard.");
  });
  on("btn-settings-report", () => openReportModal({}));

  // Updates (#318)
  const chkAutoUpd = root.querySelector("#chk-auto-updates");
  if (chkAutoUpd) {
    chkAutoUpd.onchange = async () => {
      syncSettingsFields();
      state.config.auto_check_updates = chkAutoUpd.checked;
      try {
        state.hardware = await invoke("save_config", { cfg: state.config });
      } catch (e) {
        addToast("fault", "Save failed:", e);
      }
      render();
    };
  }
  on("btn-update-check", () => checkForUpdates(true));
  on("btn-update-install", () => startInstallUpdate());
  on("btn-update-skip", () => {
    const tag = state.updater.info?.tag_name;
    if (tag) skipUpdateVersion(tag);
  });
  on("btn-update-clear-skip", () => skipUpdateVersion(""));
  on("btn-update-release", () => {
    const url = state.updater.info?.release_url;
    if (url) invoke("open_url", { url }).catch((e) => addToast("fault", "Open URL failed:", e));
  });
  on("btn-update-relaunch", () => {
    invoke("relaunch_after_update").catch((e) => addToast("fault", "Restart failed:", e));
  });
  on("btn-update-open-folder", () => {
    const p = state.updater.result?.downloaded_path;
    if (p) invoke("open_folder", { path: p }).catch((e) => addToast("fault", "Open folder failed:", e));
  });

  // Problems
  on("btn-prob-recheck", async () => {
    state.busy.hardware = true;
    render();
    try {
      state.hardware = await invoke("refresh_hardware");
    } finally {
      state.busy.hardware = false;
      render();
    }
  });
  on("btn-prob-settings", () => { state.view = "settings"; render(); });

  // Setup wizard
  on("btn-setup-detect", async () => {
    state.hardware = await invoke("refresh_hardware");
    render();
  });
  on("btn-setup-next1", async () => {
    const sel = root.querySelector("#sel-setup-gpu");
    if (sel) state.config.gpu_selector = sel.value;
    state.hardware = await invoke("save_config", { cfg: state.config });
    state.view = "setup-folder";
    render();
  });
  on("btn-setup-skip", async () => {
    state.config.setup_completed = true;
    state.hardware = await invoke("save_config", { cfg: state.config });
    state.view = "library";
    render();
  });
  on("btn-setup-browse", async () => {
    const p = await invoke("pick_directory", { title: "Choose Library Folder", startDir: state.config.library_root });
    if (p) {
      state.config.library_root = p;
      state.library = await invoke("rescan_library", { root: p });
      render();
    }
  });
  on("btn-setup-scan", async () => {
    const inp = root.querySelector("#inp-setup-lib");
    if (inp) state.config.library_root = inp.value;
    state.library = await invoke("rescan_library", { root: state.config.library_root });
    render();
  });
  on("btn-setup-back2", () => { state.view = "setup-graphics"; render(); });
  on("btn-setup-next2", async () => {
    const inp = root.querySelector("#inp-setup-lib");
    if (inp) state.config.library_root = inp.value;
    if (state.config.library_root.trim()) {
      try {
        state.library = await invoke("rescan_library", { root: state.config.library_root });
      } catch (e) {
        addToast("fault", "Scan failed:", e);
      }
    }
    state.hardware = await invoke("save_config", { cfg: state.config });
    state.view = "setup-ready";
    render();
  });
  on("btn-setup-finish", async () => {
    state.config.setup_completed = true;
    state.hardware = await invoke("save_config", { cfg: state.config });
    state.view = "library";
    if (!selectedEntry() && state.library.entries.length > 0) {
      await selectTitle(state.library.entries[0].title_id);
    } else {
      render();
    }
  });
}

function getPaletteCommands() {
  const cmds = [];
  for (const e of state.library.entries || []) {
    cmds.push({
      label: `Play ${e.display_name}`,
      cat: "Launch",
      run: async () => {
        await selectTitle(e.title_id);
        state.view = "library";
        render();
        openLaunchPrompt(e.title_id);
      },
    });
  }
  const cur = selectedEntry();
  if (cur) {
    cmds.push({
      label: "Prepare shaders & pipelines",
      cat: "Preparation",
      run: () => {
        state.view = "preparation";
        render();
        invoke("warm_title", { titleId: cur.title_id }).catch((err) => addToast("fault", "Preparation failed:", err));
      },
    });
  }
  cmds.push(
    {
      label: "Scan library folder",
      cat: "Library",
      run: async () => {
        state.library = await invoke("rescan_library", { root: state.config.library_root });
        render();
      },
    },
    {
      label: "Open shader cache folder",
      cat: "Folder",
      run: () => invoke("open_folder", { path: state.resolvedCacheDir }).catch((e) => addToast("fault", "Open folder failed:", e)),
    },
    {
      label: "Copy diagnostics report",
      cat: "Support",
      run: async () => {
        const rep = await invoke("build_diagnostics");
        await navigator.clipboard.writeText(rep);
        addToast("ok", "Copied:", "Diagnostics copied to clipboard.");
      },
    },
    {
      label: "Send crash or session report",
      cat: "Support",
      run: () => openReportModal({}),
    },
    {
      label: "Check for Boxon updates",
      cat: "Updates",
      run: () => {
        state.view = "settings";
        render();
        checkForUpdates(true);
      },
    },
    {
      label: state.config?.dark_theme ? "Switch to Daylight (light) theme" : "Switch to Pit wall (dark) theme",
      cat: "Appearance",
      run: async () => {
        state.config.dark_theme = !state.config.dark_theme;
        applyTheme();
        state.hardware = await invoke("save_config", { cfg: state.config });
        render();
      },
    },
    {
      label: "Toggle live session log",
      cat: "Diagnostics",
      run: () => {
        state.logDrawerOpen = !state.logDrawerOpen;
        renderLogDrawer();
      },
    },
    {
      label: "Auto-tune settings from hardware",
      cat: "Overlay",
      run: async () => {
        try {
          state.view = "profiles";
          const report = await invoke("auto_tune_system");
          state.config = report.config;
          state.autoTuneReport = report;
          state.overlayProfileMode = inferOverlayProfileMode(state.config);
          addToast("ok", "Auto-tuned:", `Applied recommended settings for ${report.profile.gpu_name}.`);
          render();
        } catch (e) {
          addToast("fault", "Auto-tune failed:", e);
        }
      },
    },
    { label: "Go to Library", cat: "View", run: () => { state.view = "library"; render(); } },
    { label: "Go to Preparation", cat: "View", run: () => { state.view = "preparation"; render(); } },
    { label: "Go to Overlay & Profiles", cat: "View", run: () => { state.view = "profiles"; render(); } },
    { label: "Go to Saves", cat: "View", run: () => { state.view = "saves"; render(); } },
    { label: "Go to Settings", cat: "View", run: () => { state.view = "settings"; render(); } },
    { label: "Go to Problems", cat: "View", run: () => { state.view = "problems"; render(); } }
  );
  return cmds;
}

function filteredPaletteCommands() {
  const q = state.palette.query.trim().toLowerCase();
  return getPaletteCommands().filter(
    (c) => !q || c.label.toLowerCase().includes(q) || c.cat.toLowerCase().includes(q)
  );
}

function renderPalette() {
  const backdrop = document.getElementById("palette-backdrop");
  backdrop.classList.toggle("hidden", !state.palette.open);
  if (!state.palette.open) return;

  const list = filteredPaletteCommands();
  if (state.palette.activeIdx >= list.length) state.palette.activeIdx = 0;

  const results = document.getElementById("palette-results");
  if (list.length === 0) {
    results.innerHTML = `<div class="muted" style="padding:12px;">No matching commands.</div>`;
    return;
  }
  results.innerHTML = list
    .map(
      (c, i) => `
      <button class="palette-row ${i === state.palette.activeIdx ? "active" : ""}" data-pal-idx="${i}" type="button">
        <span>${esc(c.label)}</span>
        <span class="palette-cat">${esc(c.cat)}</span>
      </button>`
    )
    .join("");
  results.querySelectorAll(".palette-row").forEach((row) => {
    row.onclick = () => {
      const idx = Number(row.dataset.palIdx);
      state.palette.open = false;
      state.palette.query = "";
      renderPalette();
      list[idx]?.run();
    };
  });
}

function closeContextMenu() {
  const menu = document.getElementById("context-menu");
  if (menu) menu.classList.add("hidden");
}

function showContextMenu(x, y, items) {
  const menu = document.getElementById("context-menu");
  if (!menu) return;
  menu.innerHTML = items
    .map((item, idx) =>
      item.sep
        ? `<div class="ctx-sep"></div>`
        : `<button class="ctx-item ${item.accent ? "accent" : ""}" data-ctx-idx="${idx}" type="button" ${item.disabled ? "disabled" : ""}>
            <span>${esc(item.label)}</span>
            ${item.shortcut ? `<span class="ctx-shortcut">${esc(item.shortcut)}</span>` : ""}
          </button>`
    )
    .join("");
  menu.classList.remove("hidden");
  const rect = menu.getBoundingClientRect();
  const clampedX = Math.min(x, window.innerWidth - rect.width - 10);
  const clampedY = Math.min(y, window.innerHeight - rect.height - 10);
  menu.style.left = `${Math.max(8, clampedX)}px`;
  menu.style.top = `${Math.max(8, clampedY)}px`;

  menu.querySelectorAll(".ctx-item").forEach((btn) => {
    btn.onclick = () => {
      const idx = Number(btn.dataset.ctxIdx);
      closeContextMenu();
      items[idx]?.run?.();
    };
  });
}

function setupGlobalEvents() {
  // Rebinding (#274): while a slot waits, the next key press is the binding. Capture phase, so
  // nothing else (palette, shortcuts) sees it. `code` is the physical key, whatever the layout.
  window.addEventListener(
    "keydown",
    (e) => {
      const cap = state.keys.capture;
      if (!cap) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      if (e.repeat) return;
      if (e.code === "Escape") {
        state.keys.capture = null;
        render();
        return;
      }
      const label = state.keys.layoutMap?.get(e.code) || e.key;
      state.keys.lastCode = label && label.length === 1 ? label.toUpperCase() : label || e.code;
      applyKeyEdit({ op: "bind", action: cap.action, slot: cap.slot, dom_code: e.code, replace: false });
    },
    true
  );
  // Focus loss cancels a waiting capture, so the first key typed after coming back is not
  // taken as the new binding by surprise.
  window.addEventListener("blur", () => {
    if (!state.keys.capture) return;
    state.keys.capture = null;
    render();
  });
  navigator.keyboard?.getLayoutMap?.().then((m) => {
    state.keys.layoutMap = m;
    // `auto` follows the host's layout, which the backend only learns from the probe.
    state.keys.view = null;
    state.keys.failed = false;
    if (state.view === "settings") render();
  }).catch(() => {});
  document.getElementById("win-min")?.addEventListener("click", () => appWindow?.minimize());
  document.getElementById("win-max")?.addEventListener("click", () => appWindow?.toggleMaximize());
  document.getElementById("win-close")?.addEventListener("click", () => appWindow?.close());
  document.querySelector(".titlebar-drag")?.addEventListener("dblclick", () => appWindow?.toggleMaximize());

  window.addEventListener("contextmenu", (e) => {
    if (e.target.closest("input, textarea")) return;
    e.preventDefault();

    const card = e.target.closest("[data-select-title]");
    const hero = e.target.closest(".hero-banner");
    const targetEntry = card
      ? state.library.entries.find((g) => g.title_id === card.dataset.selectTitle)
      : hero
        ? selectedEntry()
        : null;

    if (targetEntry) {
      const busy = state.launchStatus.active;
      showContextMenu(e.clientX, e.clientY, [
        {
          label: `Play ${targetEntry.display_name}`,
          accent: true,
          disabled: busy,
          run: async () => {
            await selectTitle(targetEntry.title_id);
            openLaunchPrompt(targetEntry.title_id);
          },
        },
        {
          label: "Launch immediately",
          disabled: busy,
          run: async () => {
            await selectTitle(targetEntry.title_id);
            invoke("launch_title", { titleId: targetEntry.title_id, warmFirst: false }).catch((err) =>
              addToast("fault", "Launch failed:", err)
            );
          },
        },
        {
          label: "Prepare shaders & pipelines",
          disabled: busy,
          run: async () => {
            await selectTitle(targetEntry.title_id);
            state.view = "preparation";
            render();
            invoke("warm_title", { titleId: targetEntry.title_id }).catch((err) =>
              addToast("fault", "Preparation failed:", err)
            );
          },
        },
        { sep: true },
        {
          label: "Per-game overrides",
          run: async () => {
            await selectTitle(targetEntry.title_id);
            state.view = "profiles";
            render();
            document.getElementById("panel-title-overrides")?.scrollIntoView({ behavior: "smooth", block: "start" });
          },
        },
        {
          label: "Open game folder",
          run: () =>
            invoke("open_folder", { path: targetEntry.root_dir }).catch((err) =>
              addToast("fault", "Open folder failed:", err)
            ),
        },
        {
          label: "Copy Title ID",
          shortcut: targetEntry.title_id,
          run: async () => {
            await navigator.clipboard.writeText(targetEntry.title_id);
            addToast("ok", "Copied:", `Title ID ${targetEntry.title_id} copied.`);
          },
        },
      ]);
      return;
    }

    showContextMenu(e.clientX, e.clientY, [
      {
        label: "Quick actions",
        shortcut: "Ctrl+K",
        run: () => {
          state.palette.open = true;
          state.palette.query = "";
          state.palette.activeIdx = 0;
          renderPalette();
          const inp = document.getElementById("palette-input");
          inp.value = "";
          inp.focus();
        },
      },
      {
        label: "Scan library folder",
        run: async () => {
          state.library = await invoke("rescan_library", { root: state.config.library_root });
          state.hardware = await invoke("refresh_hardware");
          addToast("ok", "Scan complete:", `${state.library.entries.length} game(s) found.`);
          render();
        },
      },
      {
        label: state.config?.dark_theme ? "Switch to Daylight theme" : "Switch to Pit Wall theme",
        run: async () => {
          state.config.dark_theme = !state.config.dark_theme;
          applyTheme();
          state.hardware = await invoke("save_config", { cfg: state.config });
          render();
        },
      },
      { sep: true },
      {
        label: state.logDrawerOpen ? "Hide live session log" : "Show live session log",
        run: () => {
          state.logDrawerOpen = !state.logDrawerOpen;
          renderLogDrawer();
        },
      },
      {
        label: "Copy diagnostics",
        run: async () => {
          const rep = await invoke("build_diagnostics");
          await navigator.clipboard.writeText(rep);
          addToast("ok", "Copied:", "Diagnostics copied to clipboard.");
        },
      },
      {
        label: "Send crash / session report",
        run: () => openReportModal({}),
      },
    ]);
  });

  window.addEventListener("click", (e) => {
    if (!e.target.closest("#context-menu")) closeContextMenu();
  });
  window.addEventListener("blur", closeContextMenu);
  window.addEventListener("scroll", closeContextMenu, true);

  document.getElementById("btn-palette").onclick = () => {
    state.palette.open = true;
    state.palette.query = "";
    state.palette.activeIdx = 0;
    renderPalette();
    const inp = document.getElementById("palette-input");
    inp.value = "";
    inp.focus();
  };
  document.getElementById("palette-esc").onclick = () => {
    state.palette.open = false;
    renderPalette();
  };
  document.getElementById("palette-backdrop").onclick = (e) => {
    if (e.target.id === "palette-backdrop") {
      state.palette.open = false;
      renderPalette();
    }
  };
  document.getElementById("launch-modal-backdrop").onclick = (e) => {
    if (e.target.id === "launch-modal-backdrop" && state.launchModal.phase === "ask") {
      state.launchModal.open = false;
      renderLaunchModal();
    }
  };
  document.getElementById("report-modal-backdrop").onclick = (e) => {
    if (e.target.id === "report-modal-backdrop" && !state.reportModal.submitting) {
      state.reportModal.open = false;
      renderReportModal();
    }
  };
  document.getElementById("palette-input").oninput = (e) => {
    state.palette.query = e.target.value;
    state.palette.activeIdx = 0;
    renderPalette();
  };

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeContextMenu();
    if (e.key === "Escape" && state.reportModal.open && !state.reportModal.submitting) {
      state.reportModal.open = false;
      renderReportModal();
      return;
    }
    if (e.key === "Escape" && state.launchModal.open && state.launchModal.phase === "ask") {
      state.launchModal.open = false;
      renderLaunchModal();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      state.palette.open = !state.palette.open;
      state.palette.query = "";
      state.palette.activeIdx = 0;
      renderPalette();
      if (state.palette.open) {
        const inp = document.getElementById("palette-input");
        inp.value = "";
        inp.focus();
      }
      return;
    }
    if (!state.palette.open) return;
    const list = filteredPaletteCommands();
    if (e.key === "Escape") {
      state.palette.open = false;
      renderPalette();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      state.palette.activeIdx = list.length ? (state.palette.activeIdx + 1) % list.length : 0;
      renderPalette();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      state.palette.activeIdx = list.length ? (state.palette.activeIdx - 1 + list.length) % list.length : 0;
      renderPalette();
    } else if (e.key === "Enter" && list.length > 0) {
      e.preventDefault();
      const chosen = list[state.palette.activeIdx];
      state.palette.open = false;
      state.palette.query = "";
      renderPalette();
      chosen?.run();
    }
  });

  document.getElementById("btn-theme").onclick = async () => {
    state.config.dark_theme = !state.config.dark_theme;
    applyTheme();
    state.hardware = await invoke("save_config", { cfg: state.config });
    render();
  };
  document.getElementById("btn-setup").onclick = () => {
    state.view = "setup-graphics";
    render();
  };
  document.getElementById("btn-recheck").onclick = async () => {
    state.busy.hardware = true;
    try {
      state.hardware = await invoke("refresh_hardware");
      render();
    } finally {
      state.busy.hardware = false;
    }
  };
  document.getElementById("btn-logs").onclick = () => {
    state.logDrawerOpen = !state.logDrawerOpen;
    renderLogDrawer();
  };
  document.getElementById("btn-report").onclick = () => openReportModal({});
  document.getElementById("btn-log-report").onclick = () => openReportModal({});
  document.getElementById("btn-log-close").onclick = () => {
    state.logDrawerOpen = false;
    renderLogDrawer();
  };
  document.getElementById("btn-log-clear").onclick = async () => {
    await invoke("clear_session_logs");
    state.logs = [];
    renderLogDrawer();
  };
  document.getElementById("btn-log-copy").onclick = async () => {
    await navigator.clipboard.writeText(state.logs.join("\n"));
    addToast("ok", "Copied:", "Session logs copied to clipboard.");
  };
}

let lastPadAt = 0;
function pollGamepad() {
  const now = performance.now();
  if (now - lastPadAt > 200 && state.view === "library" && !state.palette.open && !state.launchModal.open && !state.reportModal.open) {
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    const pad = pads.find(Boolean);
    if (pad) {
      const entries = state.library.entries || [];
      const idx = entries.findIndex((e) => e.title_id === selectedEntry()?.title_id);
      if (pad.buttons[0]?.pressed && selectedEntry() && !state.launchStatus.active) {
        lastPadAt = now + 400;
        openLaunchPrompt(selectedEntry().title_id);
      } else if ((pad.buttons[15]?.pressed || pad.axes[0] > 0.6) && entries.length > 1) {
        lastPadAt = now;
        selectTitle(entries[(idx + 1) % entries.length].title_id);
      } else if ((pad.buttons[14]?.pressed || pad.axes[0] < -0.6) && entries.length > 1) {
        lastPadAt = now;
        selectTitle(entries[(idx - 1 + entries.length) % entries.length].title_id);
      }
    }
  }
  requestAnimationFrame(pollGamepad);
}

async function init() {
  setupGlobalEvents();
  await listen("warm-progress", (ev) => {
    state.warmProgress = ev.payload;
    syncWarmTimer();
    renderWarmOnly();
  });
  await listen("launch-status", (ev) => {
    state.launchStatus = ev.payload;
    const kind = state.launchStatus?.status?.kind;
    if (state.launchModal.open && kind && kind !== "Warming") {
      state.launchModal.open = false;
    }
    render();
  });
  await listen("notice", (ev) => {
    const { tone, prefix, body } = ev.payload;
    addToast(tone, prefix, body);
  });
  await listen("session-log-batch", (ev) => {
    const batch = Array.isArray(ev.payload) ? ev.payload : [];
    if (batch.length === 0) return;
    state.logs.push(...batch);
    if (state.logs.length > 500) {
      state.logs.splice(0, state.logs.length - 500);
    }
    if (state.logDrawerOpen) {
      renderLogDrawer();
    }
  });

  await listen("session-report-ready", (ev) => {
    const p = ev.payload || {};
    if (p.auto_prompt && !state.reportModal.open) {
      openReportModal({
        autoPrompted: true,
        kind: p.kind || "crash",
        localReportId: p.report_id || "",
        reason: p.reason || "",
      });
    }
  });
  await listen("update-progress", (ev) => {
    state.updater.progress = ev.payload || null;
    if (state.view === "settings") renderUpdateProgressOnly();
  });

  const boot = await invoke("get_bootstrap");
  state.logs = await invoke("get_session_logs");
  state.config = boot.config;
  state.library = boot.library;
  state.hardware = boot.hardware;
  state.launchStatus = boot.launch_status;
  state.warmProgress = boot.warm_progress;
  state.resolvedCacheDir = boot.resolved_cache_dir;
  state.liveLogDir = boot.live_log_dir || "";
  state.osArch = boot.os_arch;
  state.appVersion = boot.app_version || "";
  state.saves.root = boot.config.data_dir || "";

  if (!boot.config.setup_completed && boot.library.entries.length === 0) {
    state.view = "setup-graphics";
  } else {
    state.view = "library";
  }

  if (boot.library.entries.length > 0) {
    await selectTitle(boot.library.entries[0].title_id);
  } else {
    render();
  }
  if (state.config?.auto_check_updates !== false) {
    checkForUpdates(false);
  }
  requestAnimationFrame(pollGamepad);
}

init();
