#version 430 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aInstancePosScale;
layout(location = 2) in vec4 aInstanceColorMaterial;   // spell colour, spell material
layout(location = 3) in vec2 aInstanceSlotOpacity;     // chunk light slot, opacity

out vec3 fragPos;
out vec3 vertexColor;
flat out float material;
flat out uint chunkSlot;
flat out float opacity;

uniform mat4 pv;

void main() {
    vec3 worldPos = aInstancePosScale.xyz + aPos * aInstancePosScale.w;
    fragPos = worldPos;
    vertexColor = aInstanceColorMaterial.rgb;
    material = clamp(aInstanceColorMaterial.a, 0.0, 63.0);
    chunkSlot = uint(aInstanceSlotOpacity.x + 0.5);
    opacity = aInstanceSlotOpacity.y;

    gl_Position = pv * vec4(worldPos, 1.0);
}
