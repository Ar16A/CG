#version 450 core

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4  view_projection;
    vec3  camera_position;
    vec3  directional_light_direction;
    vec3  directional_light_color;
    vec3  ambient_light;
    uint  point_light_count;
    uint  spot_light_count;
    float vertex_color_strength;
} scene_uniforms;

layout(std140, set = 1, binding = 0) uniform ObjectUniforms {
    mat4  model;
    vec3  albedo;
    vec3  specular;
    float shininess;
} objectUniforms;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(location = 0) out vec3 outWorldPosition;
layout(location = 1) out vec3 outWorldNormal;
layout(location = 2) out vec3 outVertexColor;

void main() {
    vec4 worldPosition = objectUniforms.model * vec4(inPosition, 1.0);
    outWorldPosition = worldPosition.xyz;

    outWorldNormal = transpose(inverse(mat3(objectUniforms.model))) * inNormal;

    float phi = atan(inPosition.y, inPosition.x);
    outVertexColor = 0.5 + 0.5 * cos(phi + vec3(0.0, 2.0944, 4.1888));

    gl_Position = scene_uniforms.view_projection * worldPosition;
}