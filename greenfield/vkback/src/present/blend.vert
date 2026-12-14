#version 450
// The overlay panel's quad (present/blend.rs): a triangle strip over `rect` (NDC x0, y0, x1, y1).
layout(push_constant) uniform P { vec4 rect; uvec2 addr; ivec2 origin; uint width; float pq_white; vec2 inv_scale; uvec2 src_max; } p;
void main() {
    vec2 c = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    gl_Position = vec4(mix(p.rect.xy, p.rect.zw, c), 0.0, 1.0);
}
