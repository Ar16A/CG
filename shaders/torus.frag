#version 450 core

layout(location = 0) in vec3 inWorldPosition;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inShadowPosition; // ЛАБА 4: точка «глазами солнца»

layout(location = 0) out vec4 outColor;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4  view_projection;
    mat4  shadow_projection;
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

layout(set = 2, binding = 0) uniform sampler2D albedoTexture;

// ЛАБА 4: карта теней + сэмплер со сравнением глубины (LESS) одним «кортежем»
layout(set = 3, binding = 0) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform SamplingConstants {
    int   mode;
    float time;
    float strength;
    float speed;
    vec3  tint;
    float tint_amount;
} sampling;

struct PointLight {
    vec3  position;
    float intensity;
    vec3  color;
    float padding;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

// ЛАБА 4: возвращает 1.0, если точка освещена солнцем, и 0.0, если в тени.
float sunShadow(vec4 shadowPosition) {
    // переводим координату «глазами солнца» из clip space в [0..1]:
    vec3 sc = shadowPosition.xyz / shadowPosition.w; // w у ортопроекции всегда 1, деление для общности
    vec2 uv = sc.xy * 0.5 + 0.5;                     // xy: [-1..1] -> [0..1] (координаты текстуры)
    // сэмплер настроен на сравнение LESS: он сам сравнивает sc.z (наша глубина)
    // с глубиной, записанной в карте теней, и вернёт 1.0 (свет) или 0.0 (тень).
    // За краями карты вернётся белая граница (глубина 1.0) = «там всё освещено».
    return texture(shadowMap, vec3(uv, sc.z));
}

vec3 sampleAlbedo(vec2 uv) {
    float t = sampling.time * sampling.speed;
    float s = sampling.strength;
    vec3 color;

    if (sampling.mode == 1) {
        // wave distortion, multi-sample by offset uv
        vec2 offset = s * 0.06 * vec2(sin(uv.y * 18.0 + t * 2.0),
                                      cos(uv.x * 18.0 + t * 2.0));
        color = texture(albedoTexture, uv + offset).rgb;
    } else if (sampling.mode == 2) {
        // swirl
        vec2 d = uv - vec2(0.5);
        float r = length(d);
        float a = s * 6.0 * max(0.7 - r, 0.0) + 0.4 * t;
        mat2 rotation = mat2(cos(a), sin(a), -sin(a), cos(a));
        color = texture(albedoTexture, rotation * d + vec2(0.5)).rgb;
    } else if (sampling.mode == 3) {
        // kaleidoscope
        vec2 d = uv - vec2(0.5);
        float r = length(d);
        float segments = floor(3.0 + s * 3.0);
        float segment_angle = 6.28318530718 / segments;
        float a = atan(d.y, d.x) + 0.3 * t;
        a = mod(a, segment_angle);
        a = abs(a - 0.5 * segment_angle);
        color = texture(albedoTexture, vec2(0.5) + r * vec2(cos(a), sin(a))).rgb;
    } else if (sampling.mode == 4) {
        // anaglyph: two samples with different uv
        float shift = s * 0.04 * (0.5 + 0.5 * sin(t));
        float red = texture(albedoTexture, uv + vec2(shift, 0.0)).r;
        vec2 green_blue = texture(albedoTexture, uv - vec2(shift, 0.0)).gb;
        color = vec3(red, green_blue);
    } else if (sampling.mode == 5) {
        // ghosting: 8 samples with different uv
        vec3 sum = vec3(0.0);
        vec2 direction = 0.05 * s * vec2(cos(t), sin(t));
        for (int i = 0; i < 8; ++i) {
            float k = float(i) / 7.0 * 2.0 - 1.0;
            sum += texture(albedoTexture, uv + direction * k).rgb;
        }
        color = sum / 8.0;
    } else if (sampling.mode == 6) {
        // animated threshold
        vec3 c = texture(albedoTexture, uv).rgb;
        float luma = dot(c, vec3(0.299, 0.587, 0.114));
        float threshold = 0.5 + 0.35 * sin(t);
        color = mix(c, vec3(step(threshold, luma)), clamp(s, 0.0, 1.0));
    } else {
        color = texture(albedoTexture, uv).rgb;
    }

    if (sampling.mode != 0) {
        // color modulation, animated by time
        float pulse = 0.5 + 0.5 * sin(t * 2.0);
        color *= mix(vec3(1.0), sampling.tint, sampling.tint_amount * pulse);
    }

    return color;
}

vec3 blinn_phong(vec3 n, vec3 v, vec3 l, vec3 E, vec3 Kd, vec3 Ks) {
    float cos_theta = max(dot(n, l), 0.0);
    if (cos_theta == 0.0) {
        return vec3(0.0);
    }
    vec3  h       = normalize(l + v);
    float cos_phi = max(dot(n, h), 0.0);
    float spec    = pow(cos_phi, object.shininess);
    return E * (cos_theta * Kd + spec * Ks);
}

void main() {
    vec3 n = normalize(inWorldNormal);
    vec3 v = normalize(scene.camera_position - inWorldPosition);

    vec3 Kd = sampleAlbedo(inUV) * object.albedo;
    vec3 Ks = object.specular;

    vec3 color = scene.ambient_light * Kd;

    vec3 l_dir = -normalize(scene.directional_light_direction);
    vec3 sun = blinn_phong(n, v, l_dir, scene.directional_light_color, Kd, Ks);
    sun *= sunShadow(inShadowPosition); // ЛАБА 4: тень гасит солнечный свет
    color += sun;

    // точечные источники тени не отбрасывают (это дополнительное задание на «5»)
    for (uint i = 0u; i < scene.point_light_count; ++i) {
        vec3  to_light = point_lights[i].position - inWorldPosition;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3  l     = to_light * inversesqrt(dist2);
        vec3  E     = point_lights[i].color * point_lights[i].intensity / dist2;
        color += blinn_phong(n, v, l, E, Kd, Ks);
    }

    outColor = vec4(color, 1.0);
}
