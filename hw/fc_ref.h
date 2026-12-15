/*
 * Plain C++ reference for the FC layer, operating on the SAME packed weight
 * stream the kernel reads.  Used three ways:
 *   1. Mac testbench: expected values for the kernel (bit exact for int formats).
 *   2. Board host: checks the FPGA output.
 *   3. Board host: the ARM baseline (same job, same data, software).
 * Compiled for every PREC_BITS like the kernel, but it does not depend on
 * NPORTS or PORT_BYTES.
 */
#pragma once
#include "fc_params.h"

/* raw/y for rows [r0, r1) of an n x n layer.  stream points at row 0. */
void fc_ref_rows(const uint8_t* stream, const x_t* x, y_t* out, int n, int r0, int r1);

/* Whole layer, split over `threads` threads (1 = single core). */
void fc_ref(const uint8_t* stream, const x_t* x, y_t* out, int n, int threads);
