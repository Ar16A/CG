#version 450 core

// ===== Ћабораторна€ 4: шейдер конвейера теней =====
// Ётот конвейер ничего не рисует на экран: он только проецирует вершины
// матрицей теней (lookAt * ortho Ђс точки зрени€ солнцаї), и GPU сам
// записывает глубину треугольников в текстуру глубины (карту теней).
// ‘рагментного шейдера у конвейера нет вообще Ч цвет нам не нужен.

layout(location = 0) in vec3 inPosition;

layout(std140, set = 0, binding = 0) uniform ShadowUniforms {
    mat4 shadow_projection; // матрица теней, считаетс€ на CPU каждый кадр
} shadow;

layout(std140, set = 1, binding = 0) uniform ObjectUniforms {
    mat4 model;
} object;

void main() {
    gl_Position = shadow.shadow_projection * object.model * vec4(inPosition, 1.0);
}
