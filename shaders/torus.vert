#version 450 core

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4  view_projection;
    mat4  shadow_projection; // ЛАБА 4: матрица «глазами солнца» (lookAt * ортопроекция)
    vec3  camera_position;
    vec3  directional_light_direction;
    vec3  directional_light_color;
    vec3  ambient_light;
    uint  point_light_count;
} scene;

layout(std140, set = 1, binding = 0) uniform ObjectUniforms {
    mat4  model;
    vec3  albedo;
    vec3  specular;
    float shininess;
} object;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec3 outWorldPosition;
layout(location = 1) out vec3 outWorldNormal;
layout(location = 2) out vec2 outUV;
layout(location = 3) out vec4 outShadowPosition;

void main() {
    vec4 worldPosition = object.model * vec4(inPosition, 1.0);
    outWorldPosition = worldPosition.xyz;
    outWorldNormal = transpose(inverse(mat3(object.model))) * inNormal;
    outUV = inUV;

    // ЛАБА 4: проецируем ту же мировую точку матрицей солнца. Фрагментный шейдер
    // по этой координате найдёт точку на карте теней и сравнит глубины.
    outShadowPosition = scene.shadow_projection * worldPosition;

    gl_Position = scene.view_projection * worldPosition;
}
