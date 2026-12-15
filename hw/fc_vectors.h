/* Loading the test vectors written by sw/fc_ref.py (shared by testbench and host). */
#pragma once
#include "fc_params.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static inline const char* fc_fmt_name() {
    return PREC_BITS == 32 ? "fp32" : PREC_BITS == 16 ? "int16" : PREC_BITS == 8 ? "int8" : "int4";
}

static inline std::vector<uint8_t> fc_read_file(const std::string& path, size_t expect_bytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (expect_bytes && (size_t)sz != expect_bytes) {
        fprintf(stderr, "%s: %ld bytes, expected %zu\n", path.c_str(), sz, expect_bytes);
        exit(1);
    }
    std::vector<uint8_t> buf(sz);
    if (fread(buf.data(), 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", path.c_str()); exit(1); }
    fclose(f);
    return buf;
}

/* Everything one run needs, for the compiled PREC_BITS. */
struct fc_vectors {
    int n;
    double sx;
    std::vector<uint8_t> W;        /* packed stream, n * ROW_BYTES(n) */
    std::vector<x_t> x;            /* int8 or fp32 activations */
    std::vector<double> y_ref;     /* fp64 reference output */
    std::vector<int64_t> raw;      /* expected kernel output, int formats */
    std::vector<double> rowscale;  /* y = raw * rowscale * sx, int formats */
};

static inline double fc_read_sx(const std::string& dir) {
    /* tiny hand parser for the "sx": value in meta.json */
    std::vector<uint8_t> m = fc_read_file(dir + "/meta.json", 0);
    std::string s(m.begin(), m.end());
    size_t p = s.find("\"sx\"");
    if (p == std::string::npos) return 1.0;
    p = s.find(':', p);
    return atof(s.c_str() + p + 1);
}

static inline fc_vectors fc_load_vectors(const std::string& dir, int n) {
    fc_vectors v;
    v.n = n;
    v.sx = fc_read_sx(dir);
    v.W = fc_read_file(dir + "/W_" + fc_fmt_name() + ".bin", (size_t)n * ROW_BYTES(n));
    std::vector<uint8_t> xb = fc_read_file(dir + (PREC_BITS == 32 ? "/x_fp32.bin" : "/x_int8.bin"), (size_t)n * sizeof(x_t));
    v.x.resize(n);
    memcpy(v.x.data(), xb.data(), xb.size());
    std::vector<uint8_t> yb = fc_read_file(dir + "/y_ref_f64.bin", (size_t)n * 8);
    v.y_ref.resize(n);
    memcpy(v.y_ref.data(), yb.data(), yb.size());
#if PREC_BITS != 32
    std::vector<uint8_t> rb = fc_read_file(dir + "/raw_" + fc_fmt_name() + ".bin", (size_t)n * 8);
    v.raw.resize(n);
    memcpy(v.raw.data(), rb.data(), rb.size());
    std::vector<uint8_t> sb = fc_read_file(dir + "/rowscale_" + fc_fmt_name() + ".bin", (size_t)n * 8);
    v.rowscale.resize(n);
    memcpy(v.rowscale.data(), sb.data(), sb.size());
#endif
    return v;
}

/* Turn kernel output into y (double) and return relative L2 error vs y_ref. */
static inline double fc_rel_l2(const fc_vectors& v, const y_t* out, std::vector<double>* y_out = nullptr) {
    double num = 0, den = 0;
    std::vector<double> y(v.n);
    for (int r = 0; r < v.n; r++) {
#if PREC_BITS == 32
        y[r] = (double)out[r];
#else
        y[r] = (double)out[r] * v.rowscale[r] * v.sx;
#endif
        double d = y[r] - v.y_ref[r];
        num += d * d;
        den += v.y_ref[r] * v.y_ref[r];
    }
    if (y_out) *y_out = y;
    return std::sqrt(num / den);
}

/* Exactness check of the kernel output against the reference model.
 * Integer formats: bit exact.  fp32: per-element error under tol times
 * (|ref| + rms(y_ref)), i.e. 1e-4 of the output's own scale; the kernel sums
 * in a different order than the fp64 reference, so rows that cancel to near
 * zero carry fp32 rounding noise relative to their own tiny value. */
static inline int fc_count_mismatches(const fc_vectors& v, const y_t* out, const y_t* ref, double tol = 1e-4) {
    int bad = 0;
    double rms = 0;
    for (int r = 0; r < v.n; r++) rms += v.y_ref[r] * v.y_ref[r];
    rms = std::sqrt(rms / v.n);
    for (int r = 0; r < v.n; r++) {
#if PREC_BITS == 32
        double d = std::fabs((double)out[r] - (double)ref[r]);
        double mag = std::fabs((double)ref[r]) + rms;
        if (d > tol * mag) bad++;
#else
        if (out[r] != ref[r]) bad++;
#endif
    }
    return bad;
}
