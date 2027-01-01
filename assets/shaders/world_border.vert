#version 430 core

uniform mat4 uProjectionView;
uniform vec3 uWorldMin;
uniform vec3 uWorldMax;

out vec3 vWorldPos;
flat out int vAxis;

void main() {
    const vec2 corners[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(1, 1), vec2(0, 0), vec2(1, 1), vec2(0, 1));
    int face = gl_VertexID / 6;
    int axis = face / 2;
    vec2 uv = corners[gl_VertexID % 6];
    vec3 p;
    p[axis] = float(face % 2);
    p[(axis + 1) % 3] = uv.x;
    p[(axis + 2) % 3] = uv.y;
    vWorldPos = mix(uWorldMin, uWorldMax, p);
    vAxis = axis;
    gl_Position = uProjectionView * vec4(vWorldPos, 1.0);
}