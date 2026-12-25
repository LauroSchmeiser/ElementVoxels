#version 430 core

struct VoxelLightGpu {
    vec4 posIntensity; // xyz pos, w intensity
    vec4 color;        // xyz color, w unused
};

const uint MAX_LIGHTS = 4u;

struct ChunkLightIndexGpu {
    uint count;
    uint indices[4];
    uint pad[3];
};

layout(std430, binding = 10) readonly buffer LightsSSBO {
    VoxelLightGpu lights[];
};

layout(std430, binding = 11) readonly buffer ChunkIdxSSBO {
    ChunkLightIndexGpu chunkLights[];
};

in vec3 fragPos;
in vec3 vertexColor;
in vec3 normal;
in vec2 vUV;
in vec3 localPos;
in float localScale;
in float time;

flat in uint vFlags;
flat in uint vChunkSlot;

out vec4 FragColor;

uniform vec3 ambientColor;
uniform vec3 viewPos;

uniform vec3 uEyeCenterLocal;
uniform vec3 uEyeForwardLocal;

uniform int  uOverlayEnabled;
uniform vec3 uOverlayCenter;
uniform float uOverlayRadius;
uniform vec3 uOverlayColor;
uniform float uOverlayAlpha;

uniform float emission;
uniform vec3 emissionColor;

// Burns
uniform int   uBurnEnabled;
uniform float uBurn;
uniform vec3  uBurnCenter;
uniform float uBurnRadius;
uniform float uBurnNoiseScale;
uniform float uBurnEdgeWidth;
uniform vec3  uBurnEmberColor;
uniform float uBurnCharStrength;

// Materials/Textures
uniform sampler2DArray uAlbedoArray;
uniform float uMatRoughness[64];
uniform float uMatSpecular[64];
uniform float uUVScale[64];

uniform sampler2DArray uNormalArray;
uniform sampler2DArray uRoughArray;
uniform sampler2DArray uAOArray;
uniform sampler2DArray uHeightArray;

uniform bool uTerrainFadeEnabled;
uniform float uTerrainVisibility;
uniform float uTerrainFadeStart;
uniform float uTerrainFadeEnd;

uniform int uLodMode;
uniform float uLodFade;

uniform float uSpellHeat;
uniform vec3 uSpellVelocityDir;
uniform float uSpellHeatRadius;

uniform float uNormalStrength;
uniform float uHeightScale;
uniform float uAOStrength;
uniform int   uNormalYFlip;

uniform uint uExcludedMaterialCount;
uniform uint uExcludedMaterials[20];//uniform uint uTargetType;

uniform float uBrightness; // Range: 0.0 - 2.0, default 1.0
uniform float uGamma;    // Range: 0.5 - 2.5, default 1.0

const float uBaseHeight= 0.5;
const float uBaseRoughness= 1.0;
const float uBaseAO = 1.0;

const float PI = 3.14159265;
const float MIN_ALBEDO = 0.05;

float burnHash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float burnNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = burnHash13(i + vec3(0,0,0));
    float n100 = burnHash13(i + vec3(1,0,0));
    float n010 = burnHash13(i + vec3(0,1,0));
    float n110 = burnHash13(i + vec3(1,1,0));
    float n001 = burnHash13(i + vec3(0,0,1));
    float n101 = burnHash13(i + vec3(1,0,1));
    float n011 = burnHash13(i + vec3(0,1,1));
    float n111 = burnHash13(i + vec3(1,1,1));

    float n00 = mix(n000, n100, f.x);
    float n10 = mix(n010, n110, f.x);
    float n01 = mix(n001, n101, f.x);
    float n11 = mix(n011, n111, f.x);
    float n0 = mix(n00, n10, f.y);
    float n1 = mix(n01, n11, f.y);

    return mix(n0, n1, f.z);
}

float burnBayer4(vec2 p) {
    int x = int(mod(p.x, 4.0));
    int y = int(mod(p.y, 4.0));
    int idx = x + y * 4;

    int m[16] = int[16](
    0,  8,  2, 10,
    12, 4, 14, 6,
    3, 11, 1,  9,
    15, 7, 13, 5
    );

    return (float(m[idx]) + 0.5) / 16.0;
}

vec3 pulseWithTime(float time, vec3 baseColor, float speed, float intensity) {
    float pulse = (sin(time * speed) + 1.0) / 2.0; // Oscillates between 0 and 1
    float pulseFactor = 0.5 + (pulse * intensity); // Range depends on intensity
    return baseColor * pulseFactor;
}

vec3 animatedPulse(float time, vec3 baseColor) {
    // Multiple frequencies for complex effect
    float pulse1 = sin(time * 3.0) * 0.3;
    float pulse2 = sin(time * 7.0 + 1.2) * 0.2;
    float pulse3 = sin(time * 0.5) * 0.15;
    float combinedPulse = 0.8 + pulse1 + pulse2 + pulse3;
    return baseColor * combinedPulse;
}

vec3 sampleTriplanarAlbedo(uint mat, vec3 worldPos, vec3 N)
{
    vec3 w = abs(normalize(N));
    w = pow(w, vec3(4.0));
    w /= (w.x + w.y + w.z + 1e-6);

    float s = uUVScale[mat];

    vec2 uvX = worldPos.yz * s;
    vec2 uvY = worldPos.xz * s;
    vec2 uvZ = worldPos.xy * s;

    vec3 tx = texture(uAlbedoArray, vec3(uvX, float(mat))).rgb;
    vec3 ty = texture(uAlbedoArray, vec3(uvY, float(mat))).rgb;
    vec3 tz = texture(uAlbedoArray, vec3(uvZ, float(mat))).rgb;

    return tx * w.x + ty * w.y + tz * w.z;
}

float eyeRadius(vec3 localPos, vec3 eyeCenterLocal, vec3 eyeForwardLocal)
{
    vec3 eyeVec = localPos - eyeCenterLocal;
    vec3 localDir = normalize(eyeVec);

    float front = dot(localDir, normalize(eyeForwardLocal));
    if (front <= 0.15) return 999.0;

    vec3 F = normalize(eyeForwardLocal);
    vec3 upRef = abs(F.y) > 0.9 ? vec3(1,0,0) : vec3(0,1,0);
    vec3 right = normalize(cross(upRef, F));
    vec3 up = normalize(cross(F, right));

    vec2 uv = vec2(dot(localDir, up), dot(localDir, right)) / max(front, 0.15);
    return length(uv);
}

vec3 triplanarWeights(vec3 N)
{
    vec3 w = abs(normalize(N));
    w = pow(w, vec3(4.0));
    return w / (w.x + w.y + w.z + 1e-6);
}

float sampleScalarWithFallback(
sampler2DArray texArr, uint mat, vec2 uv, float baseValue, out float filled)
{
    vec4 t = texture(texArr, vec3(uv, float(mat)));
    // Consider texel/layer filled if alpha is present OR rgb has signal.
    float hasA = step(0.001, t.a);
    float hasRGB = step(0.001, dot(abs(t.rgb), vec3(1.0)));
    filled = max(hasA, hasRGB);

    return mix(baseValue, t.r, filled);
}

float sampleTriplanarScalarFallback(
sampler2DArray texArr, uint mat, vec3 p, vec3 N, float baseValue, out float filledOut)
{
    vec3 w = triplanarWeights(N);
    float s = uUVScale[mat];

    float fx, fy, fz;
    float x = sampleScalarWithFallback(texArr, mat, p.yz * s, baseValue, fx);
    float y = sampleScalarWithFallback(texArr, mat, p.xz * s, baseValue, fy);
    float z = sampleScalarWithFallback(texArr, mat, p.xy * s, baseValue, fz);

    filledOut = fx * w.x + fy * w.y + fz * w.z;
    return x * w.x + y * w.y + z * w.z;
}

vec3 sampleNormalWithFallback(
sampler2DArray texArr, uint mat, vec2 uv, vec3 baseN, out float filled)
{
    vec4 t = texture(texArr, vec3(uv, float(mat)));

    float hasA = step(0.001, t.a);
    float hasRGB = step(0.001, dot(abs(t.rgb), vec3(1.0)));
    filled = max(hasA, hasRGB);

    vec3 nTex = t.xyz * 2.0 - 1.0;
    if (uNormalYFlip != 0) nTex.y = -nTex.y;

    return normalize(mix(baseN, nTex, filled));
}

vec3 sampleTriplanarNormalFallback(
sampler2DArray texArr, uint mat, vec3 p, vec3 Ngeom, out float filledOut)
{
    vec3 w = triplanarWeights(Ngeom);
    float s = uUVScale[mat];

    float fx, fy, fz;

    // projection-local flat normal
    vec3 baseLocal = vec3(0.0, 0.0, 1.0);

    vec3 nx = sampleNormalWithFallback(texArr, mat, p.yz * s, baseLocal, fx); // X projection
    vec3 ny = sampleNormalWithFallback(texArr, mat, p.xz * s, baseLocal, fy); // Y projection
    vec3 nz = sampleNormalWithFallback(texArr, mat, p.xy * s, baseLocal, fz); // Z projection

    // Re-orient projection normals into object/world-aligned axes
    vec3 nX = normalize(vec3(nx.z, nx.x, nx.y));
    vec3 nY = normalize(vec3(ny.x, ny.z, ny.y));
    vec3 nZ = normalize(vec3(nz.x, nz.y, nz.z));

    filledOut = fx * w.x + fy * w.y + fz * w.z;
    return normalize(nX * w.x + nY * w.y + nZ * w.z);
}

void main() {
    if (uTerrainFadeEnabled) {
        float distanceFade = 1.0 - smoothstep(
        uTerrainFadeStart,
        uTerrainFadeEnd,
        distance(viewPos, fragPos)
        );

        float coverage = clamp(uTerrainVisibility * distanceFade, 0.0, 1.0);

        if (burnBayer4(gl_FragCoord.xy) >= coverage) {
            discard;
        }
    }

    float lodDither = burnBayer4(gl_FragCoord.xy + vec2(2.0, 1.0));

    if (uLodMode == 1 && lodDither < uLodFade) discard;
    if (uLodMode == 2 && lodDither >= uLodFade) discard;

    float alpha =1.0f;
    uint mat = (vFlags >> 1u) & 63u;

    vec3 Ngeom = normalize(normal);
    vec3 samplePos = localPos / max(localScale, 1e-4);

    // Height (fallback to base per material)
    float heightFilled = 0.0;
    float height = sampleTriplanarScalarFallback(
    uHeightArray, mat, samplePos, Ngeom, uBaseHeight, heightFilled
    );

    // Parallax-ish displacement along geometric normal
    samplePos += Ngeom * ((height - 0.5) * uHeightScale);

    // Albedo (existing)
    vec3 texAlbedo = sampleTriplanarAlbedo(mat, samplePos, Ngeom);

    // Normal (fallback to geometric normal)
    float normalFilled = 0.0;
    vec3 Nmap = sampleTriplanarNormalFallback(uNormalArray, mat, samplePos, Ngeom, normalFilled);
    vec3 N = normalize(mix(Ngeom, Nmap, clamp(uNormalStrength, 0.0, 1.0)));

    // Roughness (map * scalar, fallback to base)
    float roughFilled = 0.0;
    float roughTex = sampleTriplanarScalarFallback(
    uRoughArray, mat, samplePos, Ngeom, uBaseRoughness, roughFilled
    );

    float tintStrength = 0.65;
    vec3 albedo = mix(texAlbedo, texAlbedo * vertexColor, tintStrength);
    albedo = max(albedo, vec3(MIN_ALBEDO));

    vec3 V = normalize(viewPos - fragPos);

    vec3 lightAccum = vec3(0.0);
    vec3 specAccum  = vec3(0.0);

    float rough = clamp(roughTex * uMatRoughness[mat], 0.02, 1.0);
    float specStrength = clamp(uMatSpecular[mat], 0.0, 1.0);
    float shininess = mix(256.0, 8.0, rough);

    ChunkLightIndexGpu info = chunkLights[vChunkSlot];
    uint n = min(info.count, MAX_LIGHTS);

    if(n>0)
    {
        for (uint i = 0u; i < n; ++i) {
            VoxelLightGpu Lg = lights[info.indices[i]];

            vec3 lightPos = Lg.posIntensity.xyz;
            float lightIntensity = Lg.posIntensity.w;
            vec3 lightColor = Lg.color.xyz;

            vec3 toLight = lightPos - fragPos;
            float distSq = dot(toLight, toLight);
            float dist = sqrt(distSq);
            vec3 L = toLight / max(dist,  1e-4);

            float NdotL = max(dot(N, L), 0.0);
            float attenuation = 7.5 / (distSq + 1.0);
            float intensity = lightIntensity * attenuation;

            vec3 radiance = lightColor * intensity;

            lightAccum += radiance * NdotL;

            vec3 H = normalize(L + V);
            float NdotH = max(dot(N, H), 0.0);
            float spec = pow(NdotH, shininess) * specStrength * step(0.0, NdotL);
            specAccum += radiance * spec;
        }
    }
    else
    {
        lightAccum=vec3(1.0,0,0);
    }
    vec3 emiss = emission * emissionColor;

    if (mat == 9u) {
        vec3 basePos = fragPos;

        // Keep the same texture scale/space as every other material
        vec3 animatedAlbedo = sampleTriplanarAlbedo(
        mat,
        basePos + vec3(time * 0.3, time * 0.35, time * 0.25),
        N
        );

        float pulse = sin(time * 2.5) * 0.15 + 0.85;

        // preserve normal material look, just animate it a bit
        albedo = animatedAlbedo * pulse;

        // emissive overlay on top
        float emissionIntensity = 1.75 + sin(time * 2.0) * 0.3;
        emiss += vertexColor * emissionIntensity;
    }

    vec3 diffuse = lightAccum * (albedo / PI);
    float aoFilled = 0.0;
    float aoTex = sampleTriplanarScalarFallback(
    uAOArray, mat, samplePos, Ngeom, uBaseAO, aoFilled
    );
    float ao = mix(1.0, clamp(aoTex, 0.0, 1.0), clamp(uAOStrength, 0.0, 1.0));

    vec3 ambient = ambientColor * albedo * ao;

    // Burn / disintegrate
    if (uBurnEnabled != 0) {
        float burn = clamp(uBurn, 0.0, 1.0);

        float n = burnNoise3D(fragPos * uBurnNoiseScale);

        float dist01 = 0.0;
        if (uBurnRadius > 0.0) {
            dist01 = clamp(length(fragPos - uBurnCenter) / uBurnRadius, 0.0, 1.0);
        }

        float field = (n * 0.85 + (1.0 - dist01) * 0.15) - burn;

        float w = max(uBurnEdgeWidth, 1e-4);
        float alpha = smoothstep(-w, w, field);

        float d = burnBayer4(gl_FragCoord.xy);
        if (alpha <= d) discard;

        float charMask = 1.0 - smoothstep(-w, w * 2.5, field);
        albedo = mix(albedo, albedo * (1.0 - clamp(uBurnCharStrength, 0.0, 1.0)), charMask);

        float edge = 1.0 - smoothstep(0.0, w, abs(field));
        emiss += edge * uBurnEmberColor;
        alpha=0.75;
    }

    vec3 hdr = ambient + diffuse + specAccum + emiss;
    if (mat == 8u)
    {
        float r = eyeRadius(
        localPos / max(localScale, 1e-4),
        uEyeCenterLocal,
        normalize(uEyeForwardLocal)
        );

        // black center
        float pupilMask = 1.0 - smoothstep(0.18, 0.30, r);

        // black outline ring
        float outer = 1.0 - smoothstep(4.0, 4.5, r);
        float inner = 1.0 - smoothstep(1.9, 2.2, r);
        float outlineMask = clamp(outer - inner, 0.0, 1.0);

        float blackMask = max(pupilMask, outlineMask);

        albedo = mix(albedo/1.5, albedo/3, blackMask);

        diffuse = lightAccum * (albedo / PI);
        ambient = ambientColor * albedo;
        hdr = ambient + diffuse + specAccum + emiss;

        if (albedo.x + albedo.y + albedo.z < 0.3)
        {
            hdr = vec3(0.0);
        }

        hdr *= 5.35;
    }

    if (uSpellHeat > 0.0) {
        float facing = max(dot(normalize(normal), uSpellVelocityDir), 0.0);
        float n = burnNoise3D(
        fragPos / max(uSpellHeatRadius, 0.001) * 5.0
        - uSpellVelocityDir * time * 2.0
        );

        float heat = uSpellHeat * smoothstep(0.1, 0.85, facing) * mix(0.7, 1.3, n);
        hdr += heat * mix(vec3(1.5, 0.18, 0.015), vec3(2.8, 1.0, 0.15), facing);
    }

    vec3 color = pow(hdr, vec3(1.0 / (uGamma/2)));
    color = color / (color + vec3(1.0));
    color *= uBrightness;
    //vec3 color=hdr;

    if (uOverlayEnabled != 0) {
        float d = length(fragPos - uOverlayCenter);
        float fade = 2.0;
        float mask = 1.0 - smoothstep(uOverlayRadius - fade, uOverlayRadius, d);

        bool isExcluded = mat >= 20u;

        for (uint i = 0u; i < uExcludedMaterialCount && i < 20u; i++) {
            if (mat == uExcludedMaterials[i]) {
                isExcluded = true;
                break;
            }
        }

        float m = isExcluded ? 0.0 : 1.0;
       /* uint type = (vFlags >> 7u) & 7u;
        float typeMatch = (type == uTargetType) ? 1.0 : 0.0;
        m *= typeMatch;*/
        float a = clamp(uOverlayAlpha * mask * m, 0.0, 1.0);
        color = mix(color, uOverlayColor, a);
    }

    /*if(texAlbedo.x+texAlbedo.y+texAlbedo.z<0.2)
    {
        ambient=vec3(0,0,1);
    }*/

    FragColor = vec4(color, alpha);

}