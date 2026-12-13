interface D1MetaResult<T = Record<string, unknown>> {
	results: T[];
	success: boolean;
}

interface D1Prepared {
	bind(...values: unknown[]): D1Prepared;
	first<T = Record<string, unknown>>(): Promise<T | null>;
	all<T = Record<string, unknown>>(): Promise<D1MetaResult<T>>;
	run(): Promise<D1MetaResult>;
}

interface D1Db {
	prepare(query: string): D1Prepared;
}

interface R2ObjBody {
	arrayBuffer(): Promise<ArrayBuffer>;
}

interface R2PutOpts {
	httpMetadata?: {
		contentType?: string;
		contentEncoding?: string;
	};
}

interface R2Store {
	put(key: string, value: ArrayBuffer | Uint8Array | string, opts?: R2PutOpts): Promise<unknown>;
	get(key: string): Promise<R2ObjBody | null>;
	delete(key: string): Promise<void>;
}

export interface Env {
	DB: D1Db;
	REPORTS_BUCKET: R2Store;
	ADMIN_TOKEN?: string;
	RATE_SALT?: string;
}

const VALID_KINDS = new Set(["crash", "bug", "perf", "compat", "session"]);
const MAX_RAW_BYTES = 2 * 1024 * 1024;
const MAX_DECOMPRESSED_BYTES = 4 * 1024 * 1024;
const MAX_REPORTS_PER_HOUR = 10;

const CORS_HEADERS: Record<string, string> = {
	"Access-Control-Allow-Origin": "*",
	"Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
	"Access-Control-Allow-Headers": "Content-Type, Content-Encoding, Authorization, X-Boxon-Client",
};

function jsonResponse(body: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
	return new Response(JSON.stringify(body), {
		status,
		headers: {
			"Content-Type": "application/json; charset=utf-8",
			...CORS_HEADERS,
			...extraHeaders,
		},
	});
}

function scrubPaths(text: string): string {
	return text
		.replace(/\/home\/[^/\s"'<>]+/g, "~")
		.replace(/\/Users\/[^/\s"'<>]+/g, "~")
		.replace(/[A-Za-z]:\\Users\\[^\\\s"'<>]+/g, "~")
		.replace(/[A-Za-z]:\\home\\[^\\\s"'<>]+/g, "~");
}

function optStr(v: unknown, maxLen: number): string | null {
	if (typeof v !== "string") return null;
	const trimmed = v.trim();
	if (!trimmed) return null;
	return trimmed.length > maxLen ? trimmed.slice(0, maxLen) : trimmed;
}

function optNum(v: unknown): number | null {
	if (typeof v !== "number" || !Number.isFinite(v)) return null;
	return v;
}

function optInt(v: unknown): number | null {
	if (typeof v !== "number" || !Number.isFinite(v)) return null;
	return Math.trunc(v);
}

function optBoolInt(v: unknown): number | null {
	if (typeof v === "boolean") return v ? 1 : 0;
	return null;
}

async function sha256Bytes(text: string): Promise<Uint8Array> {
	const data = new TextEncoder().encode(text);
	const digest = await crypto.subtle.digest("SHA-256", data);
	return new Uint8Array(digest);
}

async function sha256Hex(text: string): Promise<string> {
	const bytes = await sha256Bytes(text);
	return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function timingSafeTokenEqual(provided: string, expected: string): Promise<boolean> {
	const [a, b] = await Promise.all([sha256Bytes(provided), sha256Bytes(expected)]);
	let diff = 0;
	for (let i = 0; i < a.length; i++) {
		diff |= a[i] ^ b[i];
	}
	return diff === 0;
}

async function isAuthorized(request: Request, env: Env): Promise<{ ok: boolean; status: number; msg: string }> {
	const expected = env.ADMIN_TOKEN?.trim();
	if (!expected) {
		return { ok: false, status: 503, msg: "ADMIN_TOKEN secret is not configured." };
	}
	const auth = request.headers.get("Authorization") || "";
	const match = /^Bearer\s+(.+)$/i.exec(auth.trim());
	if (!match) {
		return { ok: false, status: 401, msg: "Missing Bearer token." };
	}
	const eq = await timingSafeTokenEqual(match[1].trim(), expected);
	if (!eq) {
		return { ok: false, status: 401, msg: "Invalid Bearer token." };
	}
	return { ok: true, status: 200, msg: "ok" };
}

async function readBoundedBytes(stream: ReadableStream<Uint8Array> | null, maxBytes: number): Promise<Uint8Array> {
	if (!stream) return new Uint8Array(0);
	const reader = stream.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	while (true) {
		const { done, value } = await reader.read();
		if (done) break;
		if (!value || value.byteLength === 0) continue;
		total += value.byteLength;
		if (total > maxBytes) {
			await reader.cancel();
			throw new PayloadTooLargeError(`Payload exceeds ${maxBytes} bytes`);
		}
		chunks.push(value);
	}
	const out = new Uint8Array(total);
	let offset = 0;
	for (const c of chunks) {
		out.set(c, offset);
		offset += c.byteLength;
	}
	return out;
}

class PayloadTooLargeError extends Error {}

async function gzipBytes(bytes: Uint8Array): Promise<Uint8Array> {
	const input = new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"));
	return readBoundedBytes(input, MAX_DECOMPRESSED_BYTES);
}

async function gunzipBytes(bytes: Uint8Array, maxBytes: number): Promise<Uint8Array> {
	const input = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
	return readBoundedBytes(input, maxBytes);
}

function asObj(v: unknown): Record<string, unknown> | null {
	return v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

async function handleIngest(request: Request, env: Env): Promise<Response> {
	const contentLen = Number(request.headers.get("Content-Length") || "0");
	if (Number.isFinite(contentLen) && contentLen > MAX_RAW_BYTES) {
		return jsonResponse({ error: "Payload too large (max 2 MiB)." }, 413);
	}

	let rawBytes: Uint8Array;
	try {
		rawBytes = await readBoundedBytes(request.body, MAX_RAW_BYTES);
	} catch (e) {
		if (e instanceof PayloadTooLargeError) {
			return jsonResponse({ error: "Payload too large (max 2 MiB)." }, 413);
		}
		return jsonResponse({ error: "Could not read request body." }, 400);
	}
	if (rawBytes.byteLength === 0) {
		return jsonResponse({ error: "Empty request body." }, 400);
	}

	const encoding = (request.headers.get("Content-Encoding") || "").toLowerCase();
	let decodedBytes = rawBytes;
	if (encoding.includes("gzip")) {
		try {
			decodedBytes = await gunzipBytes(rawBytes, MAX_DECOMPRESSED_BYTES);
		} catch (e) {
			if (e instanceof PayloadTooLargeError) {
				return jsonResponse({ error: "Decompressed payload too large (max 4 MiB)." }, 413);
			}
			return jsonResponse({ error: "Invalid gzip body." }, 400);
		}
	} else if (encoding.trim() !== "" && encoding.trim() !== "identity") {
		return jsonResponse({ error: `Unsupported Content-Encoding: ${encoding}` }, 400);
	}

	let parsed: unknown;
	try {
		parsed = JSON.parse(new TextDecoder().decode(decodedBytes));
	} catch {
		return jsonResponse({ error: "Malformed JSON body." }, 400);
	}
	const doc = asObj(parsed);
	if (!doc) {
		return jsonResponse({ error: "JSON root must be an object." }, 400);
	}
	if (doc.schema_version !== 1) {
		return jsonResponse({ error: "Unsupported or missing schema_version (expected 1)." }, 400);
	}
	const kind = optStr(doc.kind, 32);
	if (!kind || !VALID_KINDS.has(kind)) {
		return jsonResponse({ error: "Invalid kind (expected crash|bug|perf|compat|session)." }, 400);
	}
	const appVersion = optStr(doc.app_version, 64);
	if (!appVersion) {
		return jsonResponse({ error: "Missing or empty app_version." }, 400);
	}
	const system = asObj(doc.system);
	const os = optStr(system?.os, 32);
	const arch = optStr(system?.arch, 32);
	if (!system || !os || !arch) {
		return jsonResponse({ error: "Missing system.os or system.arch." }, 400);
	}
	if (doc.summary !== undefined && doc.summary !== null) {
		if (typeof doc.summary !== "string") return jsonResponse({ error: "summary must be a string." }, 400);
		if (doc.summary.length > 2000) return jsonResponse({ error: "summary exceeds 2000 characters." }, 400);
	}
	if (doc.user_notes !== undefined && doc.user_notes !== null) {
		if (typeof doc.user_notes !== "string") return jsonResponse({ error: "user_notes must be a string." }, 400);
		if (doc.user_notes.length > 8000) return jsonResponse({ error: "user_notes exceeds 8000 characters." }, 400);
	}

	const rawIp =
		request.headers.get("CF-Connecting-IP")?.trim() ||
		request.headers.get("X-Forwarded-For")?.split(",")[0]?.trim() ||
		"0.0.0.0";
	const now = new Date();
	const hourBucket = now.toISOString().slice(0, 13);
	const ipHash = await sha256Hex(`${rawIp}:${hourBucket}:${env.RATE_SALT || "boxon-v1"}`);
	const rateRow = await env.DB.prepare(
		"INSERT INTO rate_limits (ip_hash, bucket, count) VALUES (?, ?, 1) ON CONFLICT(ip_hash, bucket) DO UPDATE SET count = count + 1 RETURNING count",
	)
		.bind(ipHash, hourBucket)
		.first<{ count: number }>();

	if ((rateRow?.count ?? 0) > MAX_REPORTS_PER_HOUR) {
		return jsonResponse(
			{ error: "Rate limit exceeded (max 10 reports/hour). Try again later or export a local bundle." },
			429,
			{ "Retry-After": "3600" },
		);
	}
	if ((rateRow?.count ?? 0) === 1) {
		const cutoff = new Date(now.getTime() - 48 * 3600 * 1000).toISOString().slice(0, 13);
		await env.DB.prepare("DELETE FROM rate_limits WHERE bucket < ?").bind(cutoff).run();
	}

	const summaryScrubbed = typeof doc.summary === "string" ? scrubPaths(doc.summary).slice(0, 2000) : null;
	if (summaryScrubbed !== null) doc.summary = summaryScrubbed;
	if (typeof doc.user_notes === "string") {
		doc.user_notes = scrubPaths(doc.user_notes).slice(0, 8000);
	}
	const logs = asObj(doc.logs);
	if (logs) {
		if (typeof logs.vk_log === "string") logs.vk_log = scrubPaths(logs.vk_log);
		if (typeof logs.session_log === "string") logs.session_log = scrubPaths(logs.session_log);
	}

	const id = crypto.randomUUID();
	const createdAt = now.toISOString();
	const yyyy = createdAt.slice(0, 4);
	const mm = createdAt.slice(5, 7);
	const r2Key = `reports/${yyyy}/${mm}/${id}.json.gz`;

	const canonical = JSON.stringify({ ...doc, server_id: id, server_created_at: createdAt });
	const gzPayload = await gzipBytes(new TextEncoder().encode(canonical));
	await env.REPORTS_BUCKET.put(r2Key, gzPayload, {
		httpMetadata: {
			contentType: "application/json",
			contentEncoding: "gzip",
		},
	});

	const gpu = asObj(doc.gpu);
	const settings = asObj(doc.settings);
	const metrics = asObj(doc.metrics);
	const session = asObj(doc.session);

	await env.DB.prepare(
		`INSERT INTO reports (
			id, created_at, kind, app_version, os, arch, distro, cpu_model,
			gpu_name, gpu_vendor, gpu_driver, vram_mb, rebar,
			console_profile, render_scale, rt_enabled,
			fps_mean, fps_p50, fps_p95, fps_1pct_low,
			faults, dropped_lists, exit_kind, exit_code,
			summary, r2_key, bundle_bytes, ip_hash
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
	)
		.bind(
			id,
			createdAt,
			kind,
			appVersion,
			os,
			arch,
			optStr(system.distro, 128),
			optStr(system.cpu_model, 160),
			optStr(gpu?.name, 160),
			optStr(gpu?.vendor, 64),
			optStr(gpu?.driver, 128),
			optInt(gpu?.vram_mb),
			optBoolInt(gpu?.rebar),
			optStr(settings?.console_profile, 64),
			optNum(settings?.render_scale),
			optBoolInt(settings?.rt_enabled),
			optNum(metrics?.fps_mean),
			optNum(metrics?.fps_p50),
			optNum(metrics?.fps_p95),
			optNum(metrics?.fps_1pct_low),
			optInt(metrics?.faults),
			optInt(metrics?.dropped_lists),
			optStr(session?.exit_kind, 64),
			optInt(session?.exit_code),
			summaryScrubbed,
			r2Key,
			gzPayload.byteLength,
			ipHash.slice(0, 16),
		)
		.run();

	return jsonResponse({ ok: true, id, created_at: createdAt }, 201);
}

async function handleAdminList(request: Request, url: URL, env: Env): Promise<Response> {
	const auth = await isAuthorized(request, env);
	if (!auth.ok) return jsonResponse({ error: auth.msg }, auth.status);

	const kind = optStr(url.searchParams.get("kind"), 32);
	const os = optStr(url.searchParams.get("os"), 32);
	const gpu = optStr(url.searchParams.get("gpu"), 120);
	const rawLimit = Number(url.searchParams.get("limit") || "50");
	const limit = Number.isFinite(rawLimit) ? Math.max(1, Math.min(100, Math.trunc(rawLimit))) : 50;

	const where: string[] = [];
	const params: unknown[] = [];
	if (kind) {
		where.push("kind = ?");
		params.push(kind);
	}
	if (os) {
		where.push("os = ?");
		params.push(os);
	}
	if (gpu) {
		where.push("gpu_name LIKE ?");
		params.push(`%${gpu}%`);
	}
	const whereSql = where.length > 0 ? `WHERE ${where.join(" AND ")}` : "";

	const rows = await env.DB.prepare(
		`SELECT id, created_at, kind, app_version, os, arch, distro, cpu_model, gpu_name, gpu_vendor, gpu_driver, vram_mb, rebar, console_profile, render_scale, rt_enabled, fps_mean, fps_p50, fps_p95, fps_1pct_low, faults, dropped_lists, exit_kind, exit_code, summary, bundle_bytes FROM reports ${whereSql} ORDER BY created_at DESC LIMIT ?`,
	)
		.bind(...params, limit)
		.all();

	const totalRow = await env.DB.prepare("SELECT COUNT(*) as cnt FROM reports").first<{ cnt: number }>();
	const byKind = await env.DB.prepare("SELECT kind, COUNT(*) as cnt FROM reports GROUP BY kind ORDER BY cnt DESC").all();
	const byOs = await env.DB.prepare("SELECT os, COUNT(*) as cnt FROM reports GROUP BY os ORDER BY cnt DESC").all();
	const topGpus = await env.DB.prepare(
		"SELECT COALESCE(gpu_name, 'Unknown') as gpu_name, COUNT(*) as cnt FROM reports GROUP BY gpu_name ORDER BY cnt DESC LIMIT 10",
	).all();

	return jsonResponse({
		total: totalRow?.cnt ?? 0,
		stats: {
			by_kind: byKind.results,
			by_os: byOs.results,
			top_gpus: topGpus.results,
		},
		reports: rows.results,
	});
}

async function handleAdminGetOne(request: Request, id: string, env: Env): Promise<Response> {
	const auth = await isAuthorized(request, env);
	if (!auth.ok) return jsonResponse({ error: auth.msg }, auth.status);

	const row = await env.DB.prepare("SELECT * FROM reports WHERE id = ?").bind(id).first<{ r2_key: string }>();
	if (!row) return jsonResponse({ error: "Report not found." }, 404);

	const obj = await env.REPORTS_BUCKET.get(row.r2_key);
	if (!obj) return jsonResponse({ error: "Report bundle missing in R2.", metadata: row }, 404);

	const gz = new Uint8Array(await obj.arrayBuffer());
	const plain = await gunzipBytes(gz, MAX_DECOMPRESSED_BYTES);
	const payload = JSON.parse(new TextDecoder().decode(plain));
	return jsonResponse({ metadata: row, report: payload });
}

async function handleAdminDeleteOne(request: Request, id: string, env: Env): Promise<Response> {
	const auth = await isAuthorized(request, env);
	if (!auth.ok) return jsonResponse({ error: auth.msg }, auth.status);

	const row = await env.DB.prepare("SELECT id, r2_key FROM reports WHERE id = ?").bind(id).first<{ id: string; r2_key: string }>();
	if (!row) return jsonResponse({ error: "Report not found." }, 404);

	await env.REPORTS_BUCKET.delete(row.r2_key);
	await env.DB.prepare("DELETE FROM reports WHERE id = ?").bind(id).run();
	return jsonResponse({ ok: true, deleted: id });
}

function adminHtmlPage(): Response {
	const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Boxon Telemetry Reports</title>
<style>
  :root { color-scheme: dark; --bg: #0b0e14; --panel: #131823; --border: #232c3d; --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --bad: #f87171; --ok: #4ade80; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.45 system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; background: var(--panel); }
  h1 { margin: 0; font-size: 18px; }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  input, select, button { background: #0f141e; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font: inherit; }
  button { cursor: pointer; background: #1e293b; font-weight: 600; }
  button.primary { background: #0284c7; border-color: #0284c7; color: #fff; }
  main { padding: 20px 24px; display: grid; gap: 16px; max-width: 1440px; margin: 0 auto; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .muted { color: var(--muted); font-size: 12px; }
  .val { font-size: 22px; font-weight: 700; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  tr:hover td { background: #182030; cursor: pointer; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #1e293b; }
  .badge-crash { background: #450a0a; color: #fca5a5; }
  pre { background: #090c11; border: 1px solid var(--border); border-radius: 6px; padding: 12px; overflow: auto; max-height: 420px; font-size: 12px; white-space: pre-wrap; word-break: break-word; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <h1>Boxon Telemetry &amp; Crash Reports</h1>
  <div class="row">
    <input id="tok" type="password" placeholder="Admin Bearer token" style="min-width:260px">
    <button id="btn-auth" class="primary" type="button">Unlock</button>
    <button id="btn-logout" type="button">Lock</button>
  </div>
</header>
<main>
  <div id="err" class="muted"></div>
  <section id="dash" class="hidden" style="display:grid;gap:16px;">
    <div class="kpis" id="kpis"></div>
    <div class="card row">
      <select id="f-kind">
        <option value="">All kinds</option>
        <option value="crash">crash</option>
        <option value="bug">bug</option>
        <option value="perf">perf</option>
        <option value="compat">compat</option>
        <option value="session">session</option>
      </select>
      <select id="f-os">
        <option value="">All OS</option>
        <option value="linux">linux</option>
        <option value="windows">windows</option>
      </select>
      <input id="f-gpu" type="text" placeholder="Filter GPU name...">
      <button id="btn-refresh" class="primary" type="button">Refresh</button>
    </div>
    <div class="card" style="overflow:auto;">
      <table>
        <thead><tr><th>Time</th><th>Kind</th><th>Ver</th><th>OS</th><th>GPU / VRAM</th><th>Profile</th><th>FPS (p50 / 1%)</th><th>Exit / Faults</th><th>Summary</th></tr></thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
    <div id="detail" class="card hidden">
      <div class="row" style="justify-content:space-between;margin-bottom:8px;">
        <strong id="detail-title">Report Detail</strong>
        <div class="row">
          <button id="btn-del" type="button" style="color:var(--bad);">Delete</button>
          <button id="btn-close-detail" type="button">Close</button>
        </div>
      </div>
      <pre id="detail-body"></pre>
    </div>
  </section>
</main>
<script>
const STORAGE_KEY = "boxon_telemetry_admin_token";
let activeId = null;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const getToken = () => sessionStorage.getItem(STORAGE_KEY) || "";

async function loadReports() {
  const tok = getToken();
  const dash = document.getElementById("dash");
  const err = document.getElementById("err");
  if (!tok) { dash.classList.add("hidden"); err.textContent = "Enter ADMIN_TOKEN above to view reports."; return; }
  const q = new URLSearchParams();
  const k = document.getElementById("f-kind").value;
  const o = document.getElementById("f-os").value;
  const g = document.getElementById("f-gpu").value.trim();
  if (k) q.set("kind", k);
  if (o) q.set("os", o);
  if (g) q.set("gpu", g);
  const res = await fetch("/admin/reports?" + q.toString(), { headers: { Authorization: "Bearer " + tok } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { dash.classList.add("hidden"); err.textContent = data.error || ("HTTP " + res.status); return; }
  err.textContent = "";
  dash.classList.remove("hidden");
  document.getElementById("kpis").innerHTML = [
    ["Total Reports", data.total],
    ["By Kind", (data.stats?.by_kind || []).map((x) => x.kind + ": " + x.cnt).join(", ") || "none"],
    ["By OS", (data.stats?.by_os || []).map((x) => x.os + ": " + x.cnt).join(", ") || "none"],
    ["Top GPU", data.stats?.top_gpus?.[0] ? (data.stats.top_gpus[0].gpu_name + " (" + data.stats.top_gpus[0].cnt + ")") : "none"],
  ].map(([label, val]) => '<div class="card"><div class="muted">' + esc(label) + '</div><div class="val" style="font-size:15px;">' + esc(val) + '</div></div>').join("");

  const tbody = document.getElementById("tbody");
  tbody.innerHTML = (data.reports || []).map((r) => {
    const fps = r.fps_p50 != null ? (Number(r.fps_p50).toFixed(1) + " / " + (r.fps_1pct_low != null ? Number(r.fps_1pct_low).toFixed(1) : "-")) : "-";
    const badgeCls = r.kind === "crash" ? "badge badge-crash" : "badge";
    const exit = (r.exit_kind || "-") + (r.faults != null ? " / f=" + r.faults : "");
    return '<tr data-id="' + esc(r.id) + '"><td>' + esc(String(r.created_at).slice(0, 19).replace("T", " ")) + '</td><td><span class="' + badgeCls + '">' + esc(r.kind) + '</span></td><td>' + esc(r.app_version) + '</td><td>' + esc(r.os + "/" + r.arch) + '</td><td>' + esc((r.gpu_name || "-") + (r.vram_mb ? " (" + r.vram_mb + "M)" : "")) + '</td><td>' + esc((r.console_profile || "-") + (r.render_scale ? " @ " + r.render_scale : "")) + '</td><td>' + esc(fps) + '</td><td>' + esc(exit) + '</td><td>' + esc(String(r.summary || "").slice(0, 90)) + '</td></tr>';
  }).join("") || '<tr><td colspan="9" class="muted">No reports match filters.</td></tr>';

  tbody.querySelectorAll("tr[data-id]").forEach((tr) => {
    tr.onclick = () => openDetail(tr.dataset.id);
  });
}

async function openDetail(id) {
  const res = await fetch("/admin/reports/" + encodeURIComponent(id), { headers: { Authorization: "Bearer " + getToken() } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { alert(data.error || ("HTTP " + res.status)); return; }
  activeId = id;
  document.getElementById("detail").classList.remove("hidden");
  document.getElementById("detail-title").textContent = "Report " + id;
  document.getElementById("detail-body").textContent = JSON.stringify(data, null, 2);
}

document.getElementById("btn-auth").onclick = () => {
  const v = document.getElementById("tok").value.trim();
  if (v) sessionStorage.setItem(STORAGE_KEY, v);
  document.getElementById("tok").value = "";
  loadReports();
};
document.getElementById("btn-logout").onclick = () => { sessionStorage.removeItem(STORAGE_KEY); loadReports(); };
document.getElementById("btn-refresh").onclick = loadReports;
document.getElementById("btn-close-detail").onclick = () => { document.getElementById("detail").classList.add("hidden"); activeId = null; };
document.getElementById("btn-del").onclick = async () => {
  if (!activeId) return;
  const res = await fetch("/admin/reports/" + encodeURIComponent(activeId), { method: "DELETE", headers: { Authorization: "Bearer " + getToken() } });
  if (res.ok) { document.getElementById("detail").classList.add("hidden"); activeId = null; loadReports(); }
};
loadReports();
</script>
</body>
</html>`;
	return new Response(html, {
		status: 200,
		headers: {
			"Content-Type": "text/html; charset=utf-8",
			"Cache-Control": "no-store",
		},
	});
}

export default {
	async fetch(request: Request, env: Env): Promise<Response> {
		if (request.method === "OPTIONS") {
			return new Response(null, { status: 204, headers: CORS_HEADERS });
		}
		const url = new URL(request.url);
		try {
			if (request.method === "GET" && url.pathname === "/v1/health") {
				return jsonResponse({ ok: true, service: "boxon-telemetry", schema_version: 1 });
			}
			if (request.method === "POST" && url.pathname === "/v1/reports") {
				return await handleIngest(request, env);
			}
			if (request.method === "GET" && url.pathname === "/admin") {
				return adminHtmlPage();
			}
			if (request.method === "GET" && url.pathname === "/admin/reports") {
				return await handleAdminList(request, url, env);
			}
			if (url.pathname.startsWith("/admin/reports/")) {
				const id = decodeURIComponent(url.pathname.slice("/admin/reports/".length));
				if (!id || id.includes("/")) return jsonResponse({ error: "Not found." }, 404);
				if (request.method === "GET") return await handleAdminGetOne(request, id, env);
				if (request.method === "DELETE") return await handleAdminDeleteOne(request, id, env);
			}
			return jsonResponse({ error: "Not found." }, 404);
		} catch (e) {
			const msg = e instanceof Error ? e.message : "Internal error";
			return jsonResponse({ error: msg }, 500);
		}
	},
};
