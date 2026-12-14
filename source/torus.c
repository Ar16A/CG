#include "torus.h"

#include <math.h>

int torus_generate(TorusVertex* vertices, unsigned int* indices,
    unsigned int u_segments, unsigned int v_segments,
    float major_radius, float minor_radius) {
    static const float two_pi = 6.28318530717958647692f;

    if (vertices == 0 || indices == 0 || u_segments < 3 || v_segments < 3) {
        return -1;
    }

    unsigned int vertex = 0;
    for (unsigned int i = 0; i <= u_segments; ++i) {
        const float u = (float)i / (float)u_segments;
        const float cu = cosf(two_pi * u);
        const float su = sinf(two_pi * u);

        for (unsigned int j = 0; j <= v_segments; ++j) {
            const float v = (float)j / (float)v_segments;
            const float cv = cosf(two_pi * v);
            const float sv = sinf(two_pi * v);
            const float ring = major_radius + minor_radius * cv;

            vertices[vertex].position[0] = ring * cu;
            vertices[vertex].position[1] = ring * su;
            vertices[vertex].position[2] = minor_radius * sv;

            vertices[vertex].normal[0] = -cv * cu;
            vertices[vertex].normal[1] = -cv * su;
            vertices[vertex].normal[2] = -sv;

            vertices[vertex].uv[0] = u;
            vertices[vertex].uv[1] = v;

            ++vertex;
        }
    }

    unsigned int index = 0;
    const unsigned int stride = v_segments + 1;
    for (unsigned int i = 0; i < u_segments; ++i) {
        for (unsigned int j = 0; j < v_segments; ++j) {
            const unsigned int a = i * stride + j;
            const unsigned int b = a + stride;

            indices[index++] = a;
            indices[index++] = b;
            indices[index++] = a + 1;

            indices[index++] = a + 1;
            indices[index++] = b;
            indices[index++] = b + 1;
        }
    }

    return 0;
}