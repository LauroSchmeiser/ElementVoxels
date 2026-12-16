#version 330 core
in vec2 vUv;
in vec3 vColor;
out vec4 FragColor;

in vec3 vWorldPos;
flat in float vDistanceFade;

uniform vec3 uCameraPos;
uniform float uFadeStart;
uniform float uFadeEnd;

uniform float time;
uniform float uGamma;
uniform float uBrightness;

float hash(vec2 p) {
    p = vec2(
    dot(p, vec2(127.1, 311.7)),
    dot(p, vec2(269.5, 183.3))
    );
    return fract(sin(p.x + p.y) * 43758.5453123);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);

    float a = hash(i + vec2(0.0, 0.0));
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));

    vec2 u = f * f * (3.0 - 2.0 * f);

    return mix(a, b, u.x)
    + (c - a) * u.y * (1.0 - u.x)
    + (d - b) * u.x * u.y;
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;

    for (int i = 0; i < 4; ++i) {
        v += a * noise(p);
        p *= 2.0;
        a *= 0.5;
    }

    return v;
}

float bayer4(vec2 p) {
    int x = int(mod(p.x, 4.0));
    int y = int(mod(p.y, 4.0));

    int m[16] = int[16](
    0, 8, 2, 10,
    12, 4, 14, 6,
    3, 11, 1, 9,
    15, 7, 13, 5
    );

    return (float(m[x + y * 4]) + 0.5) / 16.0;
}

void main() {
    if (vDistanceFade > 0.5) {
        float coverage = 1.0 - smoothstep(
        uFadeStart,
        uFadeEnd,
        distance(uCameraPos, vWorldPos)
        );

        if (bayer4(gl_FragCoord.xy) >= coverage) discard;
    }

    vec2 uv = vUv;
    float r = length(uv * 2.0);

    if (r > 1.0)
    discard;

    float aura = exp(-r * r * 2.5);
    float turbulenceMask = smoothstep(0.3, 1.0, r);

    float corona = smoothstep(0.95, 0.55, r);

    float t = fbm(uv * 5.0 + time * 0.7);
    float t2 = fbm(uv * 11.0 - time * 0.9 + vec2(3.1, 4.2));
    float turb = mix(t, t2, 0.5);

    aura *= mix(1.0, 0.75 + turb * 0.35, turbulenceMask);

    float intensity = clamp(
    aura * (1.0 + 0.8 * turb)
    + corona * (0.6 + 0.6 * turb),
    0.0,
    2.0
    );

    // HDR color
    vec3 hdr = vColor * (0.6 + 0.8 * intensity);

    // Gamma + tone mapping + brightness
    vec3 color = pow(hdr, vec3(1.0 / (uGamma / 2.0)));
    color = color / (color + vec3(1.0));
    color *= uBrightness;

    float edge0 = 0.92;
    float edge1 = 1.00;
    float circleMask = smoothstep(edge1, edge0, r);

    float alpha = clamp(
    (intensity * 0.85) * circleMask,
    0.0,
    1.0
    );

    if (alpha < 0.001)
    discard;

    FragColor = vec4(color * alpha, alpha);
}