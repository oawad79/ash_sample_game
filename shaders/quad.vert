#version 450
layout(push_constant) uniform PC { vec4 rect; vec4 color; vec2 screen; } pc;
layout(location = 0) out vec4 v_color;

void main() {
    // 4 vertices as a triangle strip: (0,0) (1,0) (0,1) (1,1)
    vec2 corner = vec2(gl_VertexIndex & 1, (gl_VertexIndex >> 1) & 1);
    vec2 px = pc.rect.xy + corner * pc.rect.zw;      // pixel coords, y down
    gl_Position = vec4(px / pc.screen * 2.0 - 1.0, 0.0, 1.0);
    v_color = pc.color;
}