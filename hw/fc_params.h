/*
 * Batch-1 fully connected layer, y = W x, on the Ultra96-V2.
 * Shared compile-time parameters and data layout.  Included by the HLS kernel,
 * the C++ reference, the laptop testbench and the board host, so all four agree
 * on the byte layout of the weight stream.
 *
 * The three design knobs are compile-time macros (one bitstream per setting):
 *   PREC_BITS  weight storage precision: 32 (fp32), 16, 8, 4 (int4, grouped)
 *   NPORTS     number of DRAM ports streaming weights in parallel: 1..4
 *   PORT_BYTES bytes per beat of each port: 4 (32-bit), 8 (64-bit), 16 (128-bit)
 * and read-pattern options for the compute-free read probe, kernel source
 * hw/krnl_rd.cpp instead of krnl_fc.cpp; all default to the plain y = W x kernel:
 *   RD_ONLY         1: the kernel only reads W (no multiply). Per row it outputs
 *                   (sum of the row's 32-bit words) & 0xFFFFFF, so no read can be optimized away.
 *   RD_ROW_STRIDE   rows are visited in the order k*S mod rows, each row one contiguous burst
 *                   run; S must be coprime with the port's row count (S = 1: plain order).
 *   RD_BEAT_OFFSET  the kernel reads from w + this many beats; the host copies the weights to
 *                   the same byte offset, so the data are unchanged but the DRAM addresses
 *                   (and the 4 KB burst boundaries) shift by RD_BEAT_OFFSET * PORT_BYTES.
 * and one placement option (default 0, the layout of every measured build):
 *   ALT_ROWS   0: port p owns a contiguous block of rows [p*rpp, (p+1)*rpp)
 *              1: rows alternated, port p owns rows p, p+NPORTS, p+2*NPORTS, ...
 *                 The weight stream is the same natural-order stream; port p's
 *                 pointer starts at row p and the kernel steps NPORTS rows per
 *                 row, so the ports read neighbouring rows at the same time.
 *                 Output: port p writes y[p], y[p+NPORTS], ... (stride NPORTS).
 *
 * Weight stream layout (little-endian, written by sw/fc_ref.py):
 *   rows back to back, ROW_BYTES each; port p owns rows [p*rpp, (p+1)*rpp)
 *   with rpp = ceil(n / NPORTS); the last port may own fewer rows.
 *   fp32 : n float32              int16: n int16             int8: n int8
 *   int4 : 32 uint8 group scales (one per group of 128 weights, zero padded),
 *          then n/2 bytes, two 4-bit two's-complement weights per byte,
 *          low nibble = even k, high nibble = odd k.
 * Output per row: fp32 -> float; integer formats -> int64 raw accumulator
 *   raw[r] = sum_k q[r][k] * x8[k]                      (int16, int8)
 *   raw[r] = sum_g s_g * sum_{k in g} q[r][k] * x8[k]   (int4)
 * and the host finishes y[r] = raw[r] * rowscale[r] * sx.
 */
#pragma once
#include <stddef.h> /* size_t; Vitis HLS does not pull it in through stdint.h */
#include <stdint.h>

/* A build can pin the three knobs in a 3-line fc_build.h placed next to this
 * header (the Vitis Application component copies sources, so dropping the file
 * into its src folder selects the configuration without compiler flags). */
#if defined(__has_include)
#if __has_include("fc_build.h")
#include "fc_build.h"
#endif
#endif

#ifndef PREC_BITS
#define PREC_BITS 8
#endif
#ifndef NPORTS
#define NPORTS 1
#endif
#ifndef PORT_BYTES
#define PORT_BYTES 16
#endif
#ifndef ALT_ROWS
#define ALT_ROWS 0
#endif
#ifndef RD_ONLY
#define RD_ONLY 0
#endif
#ifndef RD_ROW_STRIDE
#define RD_ROW_STRIDE 1
#endif
#ifndef RD_BEAT_OFFSET
#define RD_BEAT_OFFSET 0
#endif
/* AXI read options of the weight ports. Defaults are the values of every measured build
 * except p8n1_b256o64 (burst 256, 64 outstanding). AXI4 allows at most 256 beats per burst. */
#ifndef AXI_BURST
#define AXI_BURST 64
#endif
#ifndef AXI_OUTSTANDING
#define AXI_OUTSTANDING 16
#endif
#if (RD_ROW_STRIDE != 1 || RD_BEAT_OFFSET != 0) && !RD_ONLY
#error "RD_ROW_STRIDE and RD_BEAT_OFFSET are options of the read-only probe: set RD_ONLY=1 and build hw/krnl_rd.cpp"
#endif
#if RD_ONLY && ALT_ROWS
#error "RD_ONLY and ALT_ROWS are separate experiments; use one"
#endif

#define N_MAX 4096                 /* largest layer the kernel accepts */
#define GROUP 128                  /* int4 group size (weights per scale) */
#define SCALE_BYTES (N_MAX / GROUP)/* 32 scale bytes per int4 row, fixed */
#define WORDS_PER_BEAT (PORT_BYTES / 4)

#if PREC_BITS == 32
#define LANES (WORDS_PER_BEAT * 1)
#define ROW_BYTES(n) ((n) * 4)
#elif PREC_BITS == 16
#define LANES (WORDS_PER_BEAT * 2)
#define ROW_BYTES(n) ((n) * 2)
#elif PREC_BITS == 8
#define LANES (WORDS_PER_BEAT * 4)
#define ROW_BYTES(n) ((n) * 1)
#elif PREC_BITS == 4
#define LANES (WORDS_PER_BEAT * 8)
#define ROW_BYTES(n) (SCALE_BYTES + (n) / 2)
#define SCALE_BEATS (SCALE_BYTES / PORT_BYTES)            /* 8, 4 or 2 beats */
#define GROUP_BEATS ((GROUP * PREC_BITS / 8) / PORT_BYTES) /* 16, 8 or 4 beats */
#else
#error "PREC_BITS must be 32, 16, 8 or 4"
#endif

#define BEATS_PER_ROW(n) (ROW_BYTES(n) / PORT_BYTES)

/* One beat of a weight port.  A struct of 32-bit words synthesizes to one
 * PORT_BYTES*8-bit wide AXI data word and compiles as plain C++ on any host. */
struct beat_t {
    uint32_t w[WORDS_PER_BEAT];
};

#if PREC_BITS == 32
typedef float x_t;      /* activation element as the kernel reads it */
typedef float y_t;      /* kernel output element */
#else
typedef int8_t x_t;
typedef int64_t y_t;
#endif

/* Row placement.  Port p owns local rows i = 0..fc_rows_of_port-1; local row i is
 *   block layout (ALT_ROWS 0): global row p*rpp + i, rows contiguous in the stream
 *   alternated   (ALT_ROWS 1): global row i*NPORTS + p
 * fc_row_offset: first global row of port p (the port's w and y pointers start there).
 * fc_row_step: global rows between consecutive local rows (also the stride of y writes). */
static inline int fc_rows_per_port(int n) { return (n + NPORTS - 1) / NPORTS; }
static inline int fc_rows_of_port(int n, int p) {
#if ALT_ROWS
    return (p < n) ? (n - p + NPORTS - 1) / NPORTS : 0;
#else
    int rpp = fc_rows_per_port(n);
    int r0 = p * rpp;
    int r1 = r0 + rpp;
    if (r1 > n) r1 = n;
    return (r1 > r0) ? (r1 - r0) : 0;
#endif
}
static inline int fc_row_offset(int n, int p) {
#if ALT_ROWS
    (void)n;
    return p;
#else
    return p * fc_rows_per_port(n);
#endif
}
static inline int fc_row_step() { return ALT_ROWS ? NPORTS : 1; }
static inline int fc_global_row(int n, int p, int i) { return fc_row_offset(n, p) + i * fc_row_step(); }

/* Kernel signature: one (w, x, y) triple per port, then n and n_iter.
 * All ports get the same x buffer; w and y are per-port slices. */
#define FC_PORT_ARGS(p) const beat_t* w##p, const x_t* x##p, y_t* y##p
#if NPORTS == 1
#define FC_KERNEL_ARGS FC_PORT_ARGS(0), int n, int n_iter
#elif NPORTS == 2
#define FC_KERNEL_ARGS FC_PORT_ARGS(0), FC_PORT_ARGS(1), int n, int n_iter
#elif NPORTS == 3
#define FC_KERNEL_ARGS FC_PORT_ARGS(0), FC_PORT_ARGS(1), FC_PORT_ARGS(2), int n, int n_iter
#elif NPORTS == 4
#define FC_KERNEL_ARGS FC_PORT_ARGS(0), FC_PORT_ARGS(1), FC_PORT_ARGS(2), FC_PORT_ARGS(3), int n, int n_iter
#else
#error "NPORTS must be 1..4"
#endif

extern "C" void krnl_fc(FC_KERNEL_ARGS);
