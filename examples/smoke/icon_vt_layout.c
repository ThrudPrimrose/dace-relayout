/* Copyright 2026 ETH Zurich and the relayout authors. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
/* ICON VT sub-computation: vertical + edge gather, two storage orders, three precisions, and a
 * staged (shared-memory style) load variant. Build:
 *   cc -O3 -march=native -fopenmp -DREAL=double icon_vt_layout.c -o vt_fp64
 *   cc -O3 -march=native -fopenmp -DREAL=float  icon_vt_layout.c -o vt_fp32
 *   cc -O3 -march=native -fopenmp -DREAL=_Float16 icon_vt_layout.c -o vt_fp16
 * Run: OMP_NUM_THREADS=8 ./vt_fp64 [NE] [NL] [NC] [reps]
 *
 * Layouts:
 *   good (klev-first, vertical-first): vn[e*NL + k], w[c*NL + k]  (levels contiguous per cell)
 *   bad  (klon-first, horizontal-first): vn[k*NE + e], w[k*NC + c] (cells contiguous per level)
 * The kernel reads vn[e,k], vn[e,k-1], w[c0,k], w[c1,k] and writes out[e,k].
 */

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef REAL
#define REAL double
#endif

#define TILE_E 64
#define TILE_K 16

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *values, int n) {
    qsort(values, (size_t)n, sizeof(double), cmp_double);
    return values[n / 2];
}

int main(int argc, char **argv) {
    int ne = argc > 1 ? atoi(argv[1]) : 131072;
    int nl = argc > 2 ? atoi(argv[2]) : 90;
    int nc = argc > 3 ? atoi(argv[3]) : 131072;
    int reps = argc > 4 ? atoi(argv[4]) : 20;
    size_t vn_elems = (size_t)ne * nl, w_elems = (size_t)nc * nl;
    REAL *vn = malloc(vn_elems * sizeof(REAL));
    REAL *w = malloc(w_elems * sizeof(REAL));
    REAL *out = malloc(vn_elems * sizeof(REAL));
    long *cell = malloc((size_t)ne * 2 * sizeof(long));
    double *samples = malloc((size_t)reps * sizeof(double));
    if (!vn || !w || !out || !cell || !samples) return 1;
    for (size_t i = 0; i < vn_elems; ++i) vn[i] = (REAL)((double)(i % 1000) * 1e-3);
    for (size_t i = 0; i < w_elems; ++i) w[i] = (REAL)((double)(i % 997) * 1e-3);
    for (int e = 0; e < ne; ++e) {
        cell[2 * e] = e % nc;
        cell[2 * e + 1] = (e * 7 + 3) % nc;
    }
    const double bytes = 5.0 * (double)ne * (double)nl * (double)sizeof(REAL);
    const double copy_bytes = 2.0 * (double)vn_elems * (double)sizeof(REAL);
    char dtype[16];
    snprintf(dtype, sizeof dtype, "%s", sizeof(REAL) == 8 ? "fp64" : sizeof(REAL) == 4 ? "fp32" : "fp16");

    /* 1. Pure copy bandwidth for this dtype (layout independent). */
    for (int r = 0; r < reps; ++r) {
        double t0 = now();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < vn_elems; ++i) out[i] = vn[i];
        samples[r] = now() - t0;
    }
    printf("%s,copy,copy,%.6f,%.3f\n", dtype, median(samples, reps) * 1e3, copy_bytes / median(samples, reps) / 1e9);

    /* 2. Naive good layout: levels contiguous per cell. */
    for (int r = 0; r < reps; ++r) {
        double t0 = now();
#pragma omp parallel for schedule(static)
        for (int e = 0; e < ne; ++e) {
            long c0 = cell[2 * e], c1 = cell[2 * e + 1];
            for (int k = 1; k < nl; ++k) {
                out[(size_t)e * nl + k] = 0.5f * vn[(size_t)e * nl + k] + 0.25f * vn[(size_t)e * nl + k - 1] +
                                          0.125f * (w[(size_t)c0 * nl + k] - w[(size_t)c1 * nl + k]);
            }
        }
        samples[r] = now() - t0;
    }
    printf("%s,good,naive,%.6f,%.3f\n", dtype, median(samples, reps) * 1e3, bytes / median(samples, reps) / 1e9);

    /* 3. Naive bad layout: cells contiguous per level. */
    for (int r = 0; r < reps; ++r) {
        double t0 = now();
#pragma omp parallel for schedule(static)
        for (int e = 0; e < ne; ++e) {
            long c0 = cell[2 * e], c1 = cell[2 * e + 1];
            for (int k = 1; k < nl; ++k) {
                out[(size_t)k * ne + e] = 0.5f * vn[(size_t)k * ne + e] + 0.25f * vn[(size_t)(k - 1) * ne + e] +
                                          0.125f * (w[(size_t)k * nc + c0] - w[(size_t)k * nc + c1]);
            }
        }
        samples[r] = now() - t0;
    }
    printf("%s,bad,naive,%.6f,%.3f\n", dtype, median(samples, reps) * 1e3, bytes / median(samples, reps) / 1e9);

    /* 4. Staged good layout: one contiguous level line per edge into a local tile; w staged too. */
    for (int r = 0; r < reps; ++r) {
        double t0 = now();
#pragma omp parallel
        {
            REAL tile_vn[TILE_E][TILE_K], tile_w0[TILE_E][TILE_K], tile_w1[TILE_E][TILE_K];
#pragma omp for schedule(static)
            for (int e0 = 0; e0 < ne; e0 += TILE_E) {
                int emax = e0 + TILE_E < ne ? e0 + TILE_E : ne;
                for (int k0 = 1; k0 < nl; k0 += TILE_K) {
                    int kmax = k0 + TILE_K < nl ? k0 + TILE_K : nl;
                    int kw = kmax - k0;
                    for (int e = e0; e < emax; ++e) {
                        long c0 = cell[2 * e], c1 = cell[2 * e + 1];
                        memcpy(tile_vn[e - e0], &vn[(size_t)e * nl + k0], (size_t)kw * sizeof(REAL));
                        memcpy(tile_w0[e - e0], &w[(size_t)c0 * nl + k0], (size_t)kw * sizeof(REAL));
                        memcpy(tile_w1[e - e0], &w[(size_t)c1 * nl + k0], (size_t)kw * sizeof(REAL));
                    }
                    for (int e = e0; e < emax; ++e) {
                        for (int k = k0; k < kmax; ++k) {
                            int kk = k - k0;
                            REAL prev = kk > 0 ? tile_vn[e - e0][kk - 1] : vn[(size_t)e * nl + k - 1];
                            out[(size_t)e * nl + k] = 0.5f * tile_vn[e - e0][kk] + 0.25f * prev +
                                                      0.125f * (tile_w0[e - e0][kk] - tile_w1[e - e0][kk]);
                        }
                    }
                }
            }
        }
        samples[r] = now() - t0;
    }
    printf("%s,good,staged,%.6f,%.3f\n", dtype, median(samples, reps) * 1e3, bytes / median(samples, reps) / 1e9);

    /* 5. Staged bad layout: stage vn by contiguous edge lines per level; w is a gather, read direct. */
    for (int r = 0; r < reps; ++r) {
        double t0 = now();
#pragma omp parallel
        {
            REAL tile_vn[TILE_K][TILE_E];
#pragma omp for schedule(static)
            for (int e0 = 0; e0 < ne; e0 += TILE_E) {
                int emax = e0 + TILE_E < ne ? e0 + TILE_E : ne;
                for (int k0 = 1; k0 < nl; k0 += TILE_K) {
                    int kmax = k0 + TILE_K < nl ? k0 + TILE_K : nl;
                    for (int k = k0; k < kmax; ++k) {
                        memcpy(tile_vn[k - k0], &vn[(size_t)k * ne + e0], (size_t)(emax - e0) * sizeof(REAL));
                    }
                    for (int e = e0; e < emax; ++e) {
                        long c0 = cell[2 * e], c1 = cell[2 * e + 1];
                        for (int k = k0; k < kmax; ++k) {
                            REAL prev = k > k0 ? tile_vn[k - 1 - k0][e - e0] : vn[(size_t)(k - 1) * ne + e];
                            out[(size_t)k * ne + e] = 0.5f * tile_vn[k - k0][e - e0] + 0.25f * prev +
                                                      0.125f * (w[(size_t)k * nc + c0] - w[(size_t)k * nc + c1]);
                        }
                    }
                }
            }
        }
        samples[r] = now() - t0;
    }
    printf("%s,bad,staged,%.6f,%.3f\n", dtype, median(samples, reps) * 1e3, bytes / median(samples, reps) / 1e9);

    double sink = 0.0;
    for (size_t i = 0; i < vn_elems; ++i) sink += (double)out[i];
    fprintf(stderr, "sink %g (ne=%d nl=%d nc=%d reps=%d threads=%d)\n", sink, ne, nl, nc, reps, omp_get_max_threads());
    free(vn);
    free(w);
    free(out);
    free(cell);
    free(samples);
    return 0;
}
