#version 430 core

in vec3 vWorldPos;
flat in int vAxis;

uniform vec3 uPlayerPos;
uniform vec3 uColor;
uniform float uFadeDistance;
uniform float uGridSpacing;
uniform float uLineWidth;
uniform float uLineAlpha;
uniform float uFillAlpha;

out vec4 fragColor;

void main() {
    float fade = 1.0 - smoothstep(uFadeDistance * 0.4, uFadeDistance, distance(vWorldPos, uPlayerPos));
    if (fade <= 0.001) discard;

    vec2 coord = vec2(vWorldPos[(vAxis + 1) % 3], vWorldPos[(vAxis + 2) % 3]) / uGridSpacing;
    vec2 pixels = abs(fract(coord - 0.5) - 0.5) / max(fwidth(coord), vec2(1e-5));
    float line = 1.0 - clamp(min(pixels.x, pixels.y) - (uLineWidth - 1.0) * 0.5, 0.0, 1.0);

    fragColor = vec4(uColor, mix(uFillAlpha, uLineAlpha, line) * fade);
}