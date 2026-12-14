#version 450
// The overlay panel's pixels (present/overlay.rs `panel`): premultiplied RGBA8, rows packed, read
// through their buffer's device address; blended ONE, ONE_MINUS_SRC_ALPHA over the held frame.
// #217: on an HDR10 swapchain (`pq_white` > 0: paper white / 10000 nits) the panel's sRGB colours
// are written as ST.2084 PQ BT.2020 at paper white (hdr.rs; the same constants as present_scale.comp),
// so the overlay is not shown at PQ's 10000 nits.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Px { uint v[]; };
layout(push_constant) uniform P {
    vec4 rect;
    uvec2 addr;
    ivec2 origin;
    uint width;
    float pq_white;
    vec2 inv_scale;
    uvec2 src_max;
} p;
layout(location = 0) out vec4 o;
const mat3 BT709_TO_BT2020 = mat3(
    vec3(0.6274039, 0.32928304, 0.043313066),
    vec3(0.06909729, 0.9195404, 0.011362316),
    vec3(0.01639144, 0.08801331, 0.89559525));
vec3 pq_oetf(vec3 y) {
    vec3 q = pow(clamp(y, 0.0, 1.0), vec3(0.1593017578125));
    return pow((0.8359375 + 18.8515625 * q) / (1.0 + 18.6875 * q), vec3(78.84375));
}
void main() {
    // INVARIANT (#400): When inv_scale == (1.0, 1.0) this is bit-identical to 1:1 indexing;
    // when the overlay worker clamps above MAX_OVERLAY_PIXELS (5K/8K) or below 640x360, it scales
    // cleanly across the destination rect anchored flush to the swapchain's right/bottom edges.
    vec2 rel = max(gl_FragCoord.xy - vec2(p.origin), vec2(0.0));
    uvec2 q = min(uvec2(rel * p.inv_scale), p.src_max);
    vec4 c = unpackUnorm4x8(Px(p.addr).v[q.y * p.width + q.x]);
    if (p.pq_white > 0.0 && c.a > 0.0) {
        vec3 s = clamp(c.rgb / c.a, 0.0, 1.0);
        vec3 lin = mix(s / 12.92, pow((s + 0.055) / 1.055, vec3(2.4)), greaterThan(s, vec3(0.04045)));
        c.rgb = pq_oetf((lin * BT709_TO_BT2020) * p.pq_white) * c.a;
    }
    o = c;
}
