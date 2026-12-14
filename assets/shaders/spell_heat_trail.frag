#version 330 core

in vec2 vTrail;
out vec4 FragColor;

uniform float uHeat;
uniform float uTime;

float hash21(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise21(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
    );
}

void main() {
    float t = vTrail.y;
    float n = noise21(vec2(vTrail.x * 4.0, t * 9.0 - uTime * 2.5));
    float taper = mix(0.85, 0.04, t) * mix(0.8, 1.15, n);
    float x = abs(vTrail.x) / max(taper, 0.01);

    float shell = (1.0 - smoothstep(0.25, 1.0, x)) * pow(1.0 - t, 1.5);
    float core = (1.0 - smoothstep(0.0, 0.35, x)) * pow(1.0 - t, 3.0);
    float flicker = mix(0.75, 1.15, n);

    vec3 color = vec3(1.0, 0.16, 0.025) * shell
    + vec3(1.0, 0.65, 0.2) * core;

    FragColor = vec4(color * uHeat * flicker * 0.7, 0.0);
}