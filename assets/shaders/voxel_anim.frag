#version 430 core

// voxel.frag without normal maps and specular, so cubes match the real voxels.
struct VoxelLightGpu { vec4 posIntensity; vec4 color; };
struct ChunkLightIndexGpu { uint count; uint indices[4]; uint pad[3]; };
layout(std430, binding = 10) readonly buffer LightsSSBO { VoxelLightGpu lights[]; };
layout(std430, binding = 11) readonly buffer ChunkIdxSSBO { ChunkLightIndexGpu chunkLights[]; };

in vec3 fragPos;
in vec3 vertexColor;
flat in float material;
flat in uint chunkSlot;
flat in float opacity;

uniform sampler2DArray uAlbedoArray;
uniform sampler2DArray uAOArray;
uniform float uUVScale[64];
uniform vec3 viewPos;
uniform float uGamma;
uniform float uBrightness;

out vec4 FragColor;

float bayer4(vec2 p) {
    const float m[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0,
                                  3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    return (m[int(mod(p.x, 4.0)) + 4 * int(mod(p.y, 4.0))] + 0.5) / 16.0;
}

void main() {
    // screen-door fade: blends into the real mesh without depth sorting
    if (bayer4(gl_FragCoord.xy) > opacity) discard;

    vec3 n = normalize(cross(dFdx(fragPos), dFdy(fragPos)));
    if (dot(n, viewPos - fragPos) < 0.0) n = -n;
    vec3 a = abs(n);
    vec2 uv = a.x > a.y && a.x > a.z ? fragPos.yz : (a.y > a.z ? fragPos.xz : fragPos.xy);
    vec3 coord = vec3(uv * uUVScale[int(material)], material);

    vec3 tex = texture(uAlbedoArray, coord).rgb;
    vec3 albedo = max(mix(tex, tex * vertexColor, 0.65), vec3(0.05));
    vec4 aoTexel = texture(uAOArray, coord);
    float ao = (aoTexel.a > 0.001 || dot(abs(aoTexel.rgb), vec3(1.0)) > 0.001) ? aoTexel.r : 1.0;

    vec3 lightAccum = vec3(0.0);
    uint count = min(chunkLights[chunkSlot].count, 4u);
    for (uint i = 0u; i < count; ++i) {
        VoxelLightGpu light = lights[chunkLights[chunkSlot].indices[i]];
        vec3 toLight = light.posIntensity.xyz - fragPos;
        float distSq = dot(toLight, toLight);
        float nDotL = max(dot(n, toLight / max(sqrt(distSq), 1e-4)), 0.0);
        lightAccum += light.color.rgb * light.posIntensity.w * (7.5 / (distSq + 1.0)) * nDotL;
    }
    if (count == 0u) lightAccum = vec3(1.0, 0.0, 0.0);   // same fallback as voxel.frag

    vec3 hdr = 0.85 * albedo * ao + lightAccum * (albedo / 3.14159265);
    if (int(material) == 9) hdr += vertexColor * 1.75;

    vec3 color = pow(hdr, vec3(2.0 / max(uGamma, 0.1)));
    color = color / (color + vec3(1.0));
    FragColor = vec4(color * uBrightness, 1.0);
}
