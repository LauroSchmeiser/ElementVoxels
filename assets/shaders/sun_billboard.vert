#version 330 core
layout(location = 0) in vec2 aQuadPos;
layout(location = 1) in vec4 aInstancePosScale;
layout(location = 2) in vec4 aInstanceColor;

out vec2 vUv;
out vec3 vColor;
out vec3 vWorldPos;
flat out float vDistanceFade;

uniform mat4 view;
uniform mat4 proj;

void main() {
    vec3 right = normalize(vec3(view[0][0], view[1][0], view[2][0]));
    vec3 up    = normalize(vec3(view[0][1], view[1][1], view[2][1]));


    vec3 worldPos = aInstancePosScale.xyz;
    float scale = aInstancePosScale.w;

    vec3 corner = worldPos + (right * aQuadPos.x + up * aQuadPos.y) * scale;

    gl_Position = proj * view * vec4(corner, 1.0);

    vUv = aQuadPos;

    vColor = aInstanceColor.rgb;

    vWorldPos = corner;
    vDistanceFade = aInstanceColor.a;
}