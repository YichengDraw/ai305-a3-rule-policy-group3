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
                      const float *restrict offsets, float *restrict grid, int mode) {
    for (int k = 0; k < n; ++k) {
        float px[288], py[288], nx[144], ny[144];
        for (int i = 0; i < 288; ++i) {
            float depth = -xyz[3*i+2];
            depth = depth < .05f ? .05f : depth;
            float scale = mode & 4 ? focal / depth : (1.0f / depth) * focal;
            px[i] = xyz[3*i] * scale + 127.5f;
            py[i] = -xyz[3*i+1] * scale + 127.5f;
        }
        for (int i = 0; i < 144; ++i) {
            float dx = px[144+i] - px[i], dy = py[144+i] - py[i];
            // CPU torch builds differ in whether the reduction uses FMA.
            float squared = (mode & 3) == 0 ? fmaf(dy, dy, dx*dx)
                          : (mode & 3) == 1 ? dx*dx + dy*dy : fmaf(dx, dx, dy*dy);
            float length = sqrtf(squared);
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

// The pose and outline are independent. Rotate, translate and subtract the
// camera in one pass, then leave matrix multiplication to the same torch BLAS.
void a3_camera_points(int n, const float *restrict local, const float *restrict poses,
                      const float *restrict cs, const float *restrict sn,
                      const float *restrict camera, float body_z, float *restrict out) {
    for (int k = 0; k < n; ++k) {
        float c = cs[k], s = sn[k];
        for (int i = 0; i < 288; ++i) {
            float x = local[i*3], y = local[i*3+1];
            out[3*i] = x*c - y*s + poses[7*k] - camera[0];
            out[3*i+1] = x*s + y*c + poses[7*k+1] - camera[1];
            out[3*i+2] = local[i*3+2] + body_z - camera[2];
        }
        out += 864;
    }
}

// Count the same two silhouette bands as the NumPy reference. Each image
// is a contiguous 256 x 256 bool mask. Keep the signed distances in double.
double a3_silhouette(int n, const double *poly, const double *edges, const double *len,
                     const unsigned char *src, const unsigned char *other,
                     const unsigned char *fg, int x0, int x1, int y0, int y1) {
    int both = 0, either = 0;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            int i = y * 256 + x;
            if (src[i]) continue;
            int pred = 1;
            for (int j = 0; j < n; ++j) {
                double dx = x - poly[2*j], dy = y - poly[2*j+1];
                double sd = (edges[2*j] * dy - edges[2*j+1] * dx) / len[j];
                if (sd < -10.) { pred = -1; break; }
                if (sd < -.5) pred = 0;
            }
            if (pred < 0 || (!pred && other[i])) continue;
            both += pred && fg[i];
            either += pred || fg[i];
        }
    }
    return either ? (double)both / either : 0.;
}
