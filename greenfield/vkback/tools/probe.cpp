// dxil-probe: translate one raw DXIL module (LLVM bitcode inside a DXBC container) with dxil-spirv,
// using the "bindless descriptor heap" interface described in README.md. Prints one JSON line.
// usage: dxil-probe in.dxil out.spv --user-dwords N --root c:SLOT,s:SLOT,u:SLOT,... [--vkmm] [--ssbo-roots]
//   [--no-compute-derivatives] [--no-mesh-derivatives]   (what the host GPU lacks: vkback shader::derivative_args)
//   [--subgroup-size <min>,<max>]                        (default 32,64; vkback shader::subgroup_probe_args)
#include "dxil_spirv_c.h"
#include <cstdint>
#ifndef _WIN32
#include <unistd.h>
#else
#include <process.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

// Descriptor-heap layout (identical bindings would be used by a VK_EXT_descriptor_buffer / descriptor_heap backend).
enum : unsigned {
	SET_RES = 0, B_SAMPLED = 0, B_STORAGE_IMG = 1, B_UTB = 2, B_STB = 3, B_SSBO_RO = 4, B_SSBO_RW = 5, B_UBO = 6, B_RTAS = 7,
	SET_SAMPLER = 1,   // binding 0: sampler heap
	SET_STATIC = 2,    // binding n: static sampler s<n> (space 0)
	SET_META = 3,      // 0: raw heap view (RO SSBO), 1: heap size UBO
};
static const unsigned USER_SPACE = 0, ROOT_SPACE = 1;

struct Ctx {
	std::map<std::string, int> res;       // histogram of what the shader asked for
	std::vector<std::string> fails;
	std::map<unsigned, unsigned> root_ord[3]; // class (cbv=0,srv=1,uav=2) -> slot -> ordinal
	unsigned num_roots = 0;
	bool ssbo_roots = false;
	unsigned push_base = 0; // words: this stage's whole push block starts here
	std::string log;
};

static const char *KIND[] = {"inv","t1d","t2d","t2dms","t3d","tcube","t1da","t2da","t2dmsa","tcubea","typedbuf","rawbuf","structbuf","cbv","sampler","tbuf","rtas","fb2d","fb2da"};
static void note(Ctx *c, const char *cls, unsigned kind, bool heap) {
	std::string k = std::string(cls) + ":" + (kind < 19 ? KIND[kind] : "?") + (heap ? ":heap" : ":bound");
	c->res[k]++;
}
static bool is_heap(const dxil_spv_d3d_binding *b) {
	return b->register_index == UINT32_MAX && b->register_space == UINT32_MAX && b->range_size == UINT32_MAX;
}
static void fail(Ctx *c, const char *cls, const dxil_spv_d3d_binding *b) {
	char buf[160];
	snprintf(buf, sizeof buf, "unmapped %s kind=%u space=%u reg=%u range=%u", cls, b->kind, b->register_space, b->register_index, b->range_size);
	c->fails.push_back(buf);
}
static void heap_bind(dxil_spv_vulkan_binding *v, unsigned set, unsigned binding, dxil_spv_vulkan_descriptor_type t) {
	memset(v, 0, sizeof *v);
	v->set = set; v->binding = binding;
	v->bindless.use_heap = DXIL_SPV_TRUE; v->bindless.heap_root_offset = 0;
	v->root_constant_index = UINT32_MAX; v->descriptor_type = t;
}
static bool root_bda(Ctx *c, int cls, const dxil_spv_d3d_binding *b, dxil_spv_vulkan_binding *v) {
	if (b->register_space != ROOT_SPACE) return false;
	auto &m = c->root_ord[cls];
	auto it = m.find(b->register_index);
	unsigned ord;
	if (it == m.end()) { // not in the metadata: give it a fresh ordinal and flag it
		ord = c->num_roots++ + c->push_base / 2; m[b->register_index] = ord;
		c->res["root-not-in-meta"]++;
	} else ord = it->second;
	memset(v, 0, sizeof *v);
	v->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
	v->root_constant_index = ord;
	return true;
}
static dxil_spv_bool srv_cb(void *u, const dxil_spv_d3d_binding *b, dxil_spv_srv_vulkan_binding *out) {
	Ctx *c = (Ctx *)u; memset(out, 0, sizeof *out);
	bool heap = is_heap(b); note(c, "srv", b->kind, heap);
	auto &v = out->buffer_binding;
	if (!heap) { if (root_bda(c, 1, b, &v)) return DXIL_SPV_TRUE; fail(c, "srv", b); return DXIL_SPV_FALSE; }
	switch (b->kind) {
	case DXIL_SPV_RESOURCE_KIND_RAW_BUFFER: case DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER:
		heap_bind(&v, SET_RES, B_SSBO_RO, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO); break;
	case DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER:
		heap_bind(&v, SET_RES, B_UTB, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER); break;
	case DXIL_SPV_RESOURCE_KIND_RT_ACCELERATION_STRUCTURE:
		heap_bind(&v, SET_RES, B_RTAS, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY); break;
	default: heap_bind(&v, SET_RES, B_SAMPLED, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY); break;
	}
	return DXIL_SPV_TRUE;
}
static dxil_spv_bool uav_cb(void *u, const dxil_spv_uav_d3d_binding *ub, dxil_spv_uav_vulkan_binding *out) {
	Ctx *c = (Ctx *)u; memset(out, 0, sizeof *out);
	const dxil_spv_d3d_binding *b = &ub->d3d_binding;
	bool heap = is_heap(b); note(c, "uav", b->kind, heap);
	if (ub->has_counter) c->res["uav-with-counter"]++;
	auto &v = out->buffer_binding;
	if (!heap) { if (root_bda(c, 2, b, &v)) return DXIL_SPV_TRUE; fail(c, "uav", b); return DXIL_SPV_FALSE; }
	switch (b->kind) {
	case DXIL_SPV_RESOURCE_KIND_RAW_BUFFER: case DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER:
		heap_bind(&v, SET_RES, B_SSBO_RW, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO); break;
	case DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER:
		heap_bind(&v, SET_RES, B_STB, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER); break;
	default: heap_bind(&v, SET_RES, B_STORAGE_IMG, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY); break;
	}
	if (ub->has_counter) heap_bind(&out->counter_binding, SET_RES, B_STB, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER);
	return DXIL_SPV_TRUE;
}
static dxil_spv_bool cbv_cb(void *u, const dxil_spv_d3d_binding *b, dxil_spv_cbv_vulkan_binding *out) {
	Ctx *c = (Ctx *)u; memset(out, 0, sizeof *out);
	bool heap = is_heap(b); note(c, "cbv", b->kind, heap);
	if (!heap && b->register_space == USER_SPACE && b->register_index == 0) { // user data root constants
		out->push_constant = DXIL_SPV_TRUE; out->vulkan.push_constant.offset_in_words = 0; return DXIL_SPV_TRUE;
	}
	if (!heap) { if (root_bda(c, 0, b, &out->vulkan.uniform_binding)) return DXIL_SPV_TRUE; fail(c, "cbv", b); return DXIL_SPV_FALSE; }
	heap_bind(&out->vulkan.uniform_binding, SET_RES, B_UBO, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_UBO);
	return DXIL_SPV_TRUE;
}
static dxil_spv_bool smp_cb(void *u, const dxil_spv_d3d_binding *b, dxil_spv_vulkan_binding *v) {
	Ctx *c = (Ctx *)u; bool heap = is_heap(b); note(c, "smp", b->kind, heap);
	memset(v, 0, sizeof *v);
	if (heap) { heap_bind(v, SET_SAMPLER, 0, DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY); return DXIL_SPV_TRUE; }
	if (b->register_space == 0) { v->set = SET_STATIC; v->binding = b->register_index; return DXIL_SPV_TRUE; }
	fail(c, "smp", b); return DXIL_SPV_FALSE;
}
static dxil_spv_bool vin_cb(void *, const dxil_spv_d3d_vertex_input *i, dxil_spv_vulkan_vertex_input *o) { o->location = i->start_row; return DXIL_SPV_TRUE; }
static void log_cb(void *u, dxil_spv_log_level l, const char *m) {
	Ctx *c = (Ctx *)u;
	if (l >= DXIL_SPV_LOG_LEVEL_WARN && c->log.size() < 2000) { c->log += m; }
}
static std::string esc(const std::string &s) {
	std::string o;
	for (char ch : s) { if (ch == '"' || ch == '\\') { o += '\\'; o += ch; } else if (ch == '\n') o += "\\n"; else if ((unsigned char)ch < 32) o += ' '; else o += ch; }
	return o;
}
#define OPT(T, ...) do { T h = { __VA_ARGS__ }; if (dxil_spv_converter_add_option(conv, &h.base) != DXIL_SPV_SUCCESS) { opt_fail += #T " "; } } while (0)

int main(int argc, char **argv) {
	if (argc < 3) return 2;
	Ctx ctx; unsigned user_dwords = 0; bool vkmm = false, legacy_coh = false, no_derivs = false, no_mesh_derivs = false;
	unsigned sg_min = 32, sg_max = 64;
	for (int i = 3; i < argc; i++) {
		if (!strcmp(argv[i], "--user-dwords") && i + 1 < argc) user_dwords = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--vkmm")) vkmm = true;
		else if (!strcmp(argv[i], "--push-base") && i + 1 < argc) ctx.push_base = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--legacy-coherent")) legacy_coh = true;
		else if (!strcmp(argv[i], "--no-compute-derivatives")) no_derivs = true;
		else if (!strcmp(argv[i], "--no-mesh-derivatives")) no_mesh_derivs = true;
		else if (!strcmp(argv[i], "--subgroup-size") && i + 1 < argc) {
			unsigned a = 0, b = 0;
			if (sscanf(argv[++i], "%u,%u", &a, &b) == 2 && a > 0 && b >= a) {
				sg_min = a;
				sg_max = b;
			}
		}
		else if (!strcmp(argv[i], "--root") && i + 1 < argc) {
			std::string s = argv[++i]; size_t p = 0;
			while (p < s.size()) {
				size_t e = s.find(',', p); if (e == std::string::npos) e = s.size();
				std::string t = s.substr(p, e - p); p = e + 1;
				if (t.size() < 3) continue;
				int cls = t[0] == 'c' ? 0 : t[0] == 's' ? 1 : 2;
				ctx.root_ord[cls][atoi(t.c_str() + 2)] = ctx.num_roots++ + ctx.push_base / 2;
			}
		}
	}
	unsigned declared_roots = ctx.num_roots + ctx.push_base / 2;
	std::ifstream f(argv[1], std::ios::binary);
	std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
	dxil_spv_set_thread_log_callback(log_cb, &ctx);
	for (int i = 3; i < argc; i++) if (!strcmp(argv[i], "--dump")) { // print LLVM IR disassembly and exit
		dxil_spv_parsed_blob b; if (dxil_spv_parse_dxil_blob(data.data(), data.size(), &b) == DXIL_SPV_SUCCESS) { const char *t; dxil_spv_parsed_blob_get_disassembled_ir(b, &t); puts(t); } return 0; }
	dxil_spv_parsed_blob blob = nullptr; dxil_spv_converter conv = nullptr;
	unsigned wg[3]={0,0,0}, wv[3]={0,0,0}, hw[2]={0,0}; std::string warn; const char *status = "ok"; std::string opt_fail; size_t spv_size = 0; unsigned stage = 0;
	if (dxil_spv_parse_dxil_blob(data.data(), data.size(), &blob) != DXIL_SPV_SUCCESS) status = "parse_fail";
	else if (dxil_spv_create_converter(blob, &conv) != DXIL_SPV_SUCCESS) status = "create_fail";
	else {
		stage = dxil_spv_parsed_blob_get_shader_stage(blob);
		dxil_spv_converter_set_root_constant_word_count(conv, user_dwords);
		dxil_spv_converter_set_root_descriptor_count(conv, declared_roots);
		dxil_spv_converter_set_srv_remapper(conv, srv_cb, &ctx);
		dxil_spv_converter_set_uav_remapper(conv, uav_cb, &ctx);
		dxil_spv_converter_set_cbv_remapper(conv, cbv_cb, &ctx);
		dxil_spv_converter_set_sampler_remapper(conv, smp_cb, &ctx);
		dxil_spv_converter_set_vertex_input_remapper(conv, vin_cb, &ctx);
		// Options: what RADV (GFX12) exposes and what vkd3d-proton turns on for it.
		OPT(dxil_spv_option_physical_storage_buffer, {DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER}, DXIL_SPV_TRUE);
		OPT(dxil_spv_option_ssbo_alignment, {DXIL_SPV_OPTION_SSBO_ALIGNMENT}, 1);
		OPT(dxil_spv_option_shader_demote_to_helper, {DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER}, DXIL_SPV_TRUE);
		OPT(dxil_spv_option_typed_uav_read_without_format, {DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT}, DXIL_SPV_TRUE);
		OPT(dxil_spv_option_scalar_block_layout, {DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT}, DXIL_SPV_TRUE, DXIL_SPV_TRUE);
		OPT(dxil_spv_option_barycentric_khr, {DXIL_SPV_OPTION_BARYCENTRIC_KHR}, DXIL_SPV_TRUE);
		// INVARIANT (#497): Defaults to (32, 64) when --subgroup-size is omitted so AMD RDNA2+
		// Wave64 is untouched; 32-lane GPUs pass --subgroup-size <min>,32 via shader::subgroup_probe_args.
		OPT(dxil_spv_option_subgroup_properties, {DXIL_SPV_OPTION_SUBGROUP_PROPERTIES}, sg_min, sg_max);
		// INVARIANT (#266): advertised only where the device enables VK_KHR_compute_shader_derivatives (umem
		// derivatives.rs); mesh and task shaders need its meshAndTaskShaderDerivatives property too.
		bool mesh_stage = stage == DXIL_SPV_STAGE_MESH || stage == DXIL_SPV_STAGE_AMPLIFICATION;
		dxil_spv_bool khr_derivs = (no_derivs || (no_mesh_derivs && mesh_stage)) ? DXIL_SPV_FALSE : DXIL_SPV_TRUE;
		OPT(dxil_spv_option_compute_shader_derivatives, {DXIL_SPV_OPTION_COMPUTE_SHADER_DERIVATIVES}, DXIL_SPV_FALSE, khr_derivs);
		OPT(dxil_spv_option_denorm_preserve_support, {DXIL_SPV_OPTION_DENORM_PRESERVE_SUPPORT}, DXIL_SPV_TRUE, DXIL_SPV_TRUE);
		OPT(dxil_spv_option_quad_control_reconvergence, {DXIL_SPV_OPTION_QUAD_CONTROL_RECONVERGENCE}, DXIL_SPV_TRUE, DXIL_SPV_TRUE, DXIL_SPV_FALSE);
		OPT(dxil_spv_option_min_precision_native_16bit, {DXIL_SPV_OPTION_MIN_PRECISION_NATIVE_16BIT}, DXIL_SPV_FALSE);
		OPT(dxil_spv_option_shader_i8_dot, {DXIL_SPV_OPTION_SHADER_I8_DOT}, DXIL_SPV_TRUE);
		OPT(dxil_spv_option_float_controls_2, {DXIL_SPV_OPTION_FLOAT_CONTROLS_2}, DXIL_SPV_FALSE);
		if (vkmm) OPT(dxil_spv_option_vulkan_memory_model, {DXIL_SPV_OPTION_VULKAN_MEMORY_MODEL}, DXIL_SPV_TRUE);
		if (legacy_coh) OPT(dxil_spv_option_shader_quirk, {DXIL_SPV_OPTION_SHADER_QUIRK}, DXIL_SPV_SHADER_QUIRK_FORCE_LEGACY_MEMORY_MODEL_COHERENT_IMAGES);
		// Meta descriptors (raw view of the whole heap, heap size), as vkd3d's heap lowering does.
		dxil_spv_converter_set_meta_descriptor(conv, DXIL_SPV_META_DESCRIPTOR_RAW_DESCRIPTOR_HEAP_VIEW,
			DXIL_SPV_META_DESCRIPTOR_KIND_READONLY_SSBO, SET_META, 0);
		dxil_spv_converter_set_meta_descriptor(conv, DXIL_SPV_META_DESCRIPTOR_RESOURCE_DESCRIPTOR_HEAP_SIZE,
			DXIL_SPV_META_DESCRIPTOR_KIND_UBO_CONTAINING_CONSTANT, SET_META, 1);
		if (dxil_spv_converter_run(conv) != DXIL_SPV_SUCCESS) status = "convert_fail";
		else if (!ctx.fails.empty()) status = "remap_fail";
		else {
			dxil_spv_compiled_spirv sp;
			if (dxil_spv_converter_get_compiled_spirv(conv, &sp) != DXIL_SPV_SUCCESS) status = "no_spirv";
			else { unsigned a=0,b=0,c=0,d=0,e=0; dxil_spv_converter_get_compute_workgroup_dimensions(conv,&a,&b,&c);
				wg[0]=a;wg[1]=b;wg[2]=c; dxil_spv_converter_get_compute_wave_size_range(conv,&a,&b,&d); wv[0]=a;wv[1]=b;wv[2]=d;
				dxil_spv_converter_get_compute_heuristic_min_wave_size(conv,&a); dxil_spv_converter_get_compute_heuristic_max_wave_size(conv,&b); hw[0]=a;hw[1]=b;
				const char *aw = dxil_spv_converter_get_analysis_warnings(conv); if (aw) warn = aw; (void)e;
				spv_size = sp.size; std::ofstream o(argv[2], std::ios::binary); o.write((const char *)sp.data, sp.size); }
		}
	}
	printf("{\"status\":\"%s\",\"stage\":%u,\"spv_size\":%zu,\"roots_declared\":%u,\"roots_total\":%u,\"user_dwords\":%u,\"opt_fail\":\"%s\",\"log\":\"%s\",\"fails\":[",
		status, stage, spv_size, declared_roots, ctx.num_roots, user_dwords, esc(opt_fail).c_str(), esc(ctx.log).c_str());
	for (size_t i = 0; i < ctx.fails.size(); i++) printf("%s\"%s\"", i ? "," : "", esc(ctx.fails[i]).c_str());
	printf("],\"wg\":[%u,%u,%u],\"wave\":[%u,%u,%u],\"hwave\":[%u,%u],\"warn\":\"%s\",\"res\":{", wg[0],wg[1],wg[2],wv[0],wv[1],wv[2],hw[0],hw[1],esc(warn).c_str());
	bool first = true;
	for (auto &kv : ctx.res) { printf("%s\"%s\":%d", first ? "" : ",", kv.first.c_str(), kv.second); first = false; }
	printf("}}\n");
	fflush(stdout);
	_exit(0); // skip static teardown of the library
}
