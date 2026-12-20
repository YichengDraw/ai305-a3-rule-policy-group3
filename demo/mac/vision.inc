// Float32 camera projection for Studio. Preserve the individual PyTorch
// rounding points on ARM as well as x86, including reciprocal then multiply.
#include <math.h>
#ifdef __clang__
#pragma clang fp contract(off)
#endif

int a3_edges_supported(void) {
#if defined(__x86_64__) && defined(__GNUC__)
    return __builtin_cpu_supports("fma") != 0;
#else
    return 1;
#endif
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("fma")))
#endif
void a3_project_edges(int n, const float *restrict xyz, float focal,
                      const float *restrict offsets, float *restrict grid) {
    for (int k = 0; k < n; ++k) {
        float px[288], py[288], nx[144], ny[144];
        for (int i = 0; i < 288; ++i) {
            float depth = -xyz[3*i+2];
            float scale = (1.0f / (depth < .05f ? .05f : depth)) * focal;
            px[i] = xyz[3*i] * scale + 127.5f;
            py[i] = -xyz[3*i+1] * scale + 127.5f;
        }
        for (int i = 0; i < 144; ++i) {
            float dx = px[144+i] - px[i], dy = py[144+i] - py[i];
            float length = sqrtf(fmaf(dy, dy, dx*dx));
            float denom = length < 1e-8f ? 1e-8f : length;
            nx[i] = -dy / denom;
            ny[i] = dx / denom;
        }
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 144; ++i) {
                grid[2*i] = 2.f * (px[i] + offsets[j]*nx[i]) / 255.f - 1.f;
                grid[2*i+1] = 2.f * (py[i] + offsets[j]*ny[i]) / 255.f - 1.f;
            }
            grid += 288;
        }
        xyz += 864;
    }
}
