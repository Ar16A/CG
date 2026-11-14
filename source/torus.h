#ifndef TORUS_H
#define TORUS_H

#ifdef __cplusplus
extern "C" {
#endif

    typedef struct TorusVertex {
        float position[3];
        float normal[3];
        float uv[2];
    } TorusVertex;

    /* vertices must have (u_segments+1)*(v_segments+1) elements,
     * indices must have u_segments*v_segments*6 elements.
     * Returns 0 on success. */
    int torus_generate(TorusVertex* vertices, unsigned int* indices,
        unsigned int u_segments, unsigned int v_segments,
        float major_radius, float minor_radius);

#ifdef __cplusplus
}
#endif

#endif /* TORUS_H */