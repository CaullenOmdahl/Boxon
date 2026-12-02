#version 450
// The overlay panel's pixels (present/overlay.rs `panel`): premultiplied RGBA8, rows packed, read
// through their buffer's device address; blended ONE, ONE_MINUS_SRC_ALPHA over the held frame.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Px { uint v[]; };
layout(push_constant) uniform P { vec4 rect; uvec2 addr; ivec2 origin; uint width; } p;
layout(location = 0) out vec4 o;
void main() {
    ivec2 q = ivec2(gl_FragCoord.xy) - p.origin;
    o = unpackUnorm4x8(Px(p.addr).v[uint(q.y) * p.width + uint(q.x)]);
}
