#version 330 core

uniform mat4 uViewProjection;
uniform vec3 uHead;
uniform vec3 uDirection;
uniform vec3 uSide;
uniform float uLength;
uniform float uWidth;

out vec2 vTrail;

void main() {
    const vec2 vertices[4] = vec2[4](
    vec2(-1.0, 0.0), vec2(1.0, 0.0),
    vec2(-1.0, 1.0), vec2(1.0, 1.0)
    );

    vec2 p = vertices[gl_VertexID];
    vec3 position = uHead
    - uDirection * (p.y * uLength)
    + uSide * (p.x * uWidth);

    vTrail = p;
    gl_Position = uViewProjection * vec4(position, 1.0);
}