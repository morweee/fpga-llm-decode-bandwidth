/*
 * HLS kernel for one batch-1 fully connected layer, y = W x.
 *
 * Structure: NPORTS identical "engines" run concurrently (HLS DATAFLOW).  Engine p
 * owns one m_axi bundle (one PS high-performance port after linking, fc-link.cfg)
 * and its own block of weight rows.  Inside an engine three processes are chained
 * through FIFOs, again with DATAFLOW:
 *
 *     fc_load     one long sequential read of the port's whole row block, one beat
 *                 (PORT_BYTES) per clock, so bursts never stop at a row boundary.
 *                 A dependent DRAM read on this board takes ~76 cycles; paying it once per
 *                 row would cost 4096 x 76 cycles = 2 ms per inference, which is
 *                 the entire int4 budget.  Hence the flat stream.
 *     fc_compute  keeps x in BRAM (it arrives through the load process, since a
 *                 bundle may have only one reading process), then per beat unpacks LANES
 *                 weights (= PORT_BYTES*8 / PREC_BITS), multiplies each by its
 *                 activation, reduces them in a tree and accumulates; emits one
 *                 value per row.  Sized so compute always keeps up with the port
 *                 (one beat per clock, II = 1): the kernel is memory bound by
 *                 construction.
 *     fc_store    writes the row results.
 *
 * Nothing about W is kept on chip, which is the point: the weights (8 to 67 MB)
 * do not fit the ZU3EG's 0.9 MB of BRAM, so every inference is a full pass over
 * DRAM and latency should follow
 *     bytes(PREC_BITS) / min(NPORTS * PORT_BYTES * f_clk, DRAM bandwidth).
 *
 * n_iter repeats the whole inference inside one kernel call so the 0.25 to 0.76 ms
 * kernel launch cost is amortized (the host divides by n_iter).
 *
 * The same file compiles with g++ (see fc_tb.cpp): the port type is a plain struct
 * of uint32_t, unknown #pragma lines are ignored, and hls::stream falls back to a
 * small software FIFO when <hls_stream.h> is not on the machine.
 */
#include "fc_params.h"

#if defined(__has_include)
#if __has_include(<hls_stream.h>)
#include <hls_stream.h>
#else
#include "hls_stream_stub.h"
#endif
#else
#include <hls_stream.h>
#endif


#if PREC_BITS == 32
/* FP_INTERLEAVE partial sums per row, partial k taking beats k, k+16, k+32, ..., so each
 * partial is touched once every FP_INTERLEAVE beats and its fadd may take several cycles
 * at one beat per clock.  The partials sit in a small array indexed by (beat mod 16), with a
 * DEPENDENCE pragma stating the distance.  (A shift register that moves every beat gave the
 * fadd no slack at 3.3 ns: HLS chained two fadds, 4.370 ns, 228.83 MHz, 2026-12-01.)
 * With 8 partials the read, fadd and write still did not fit (HLS 200-880, II = 2); 16 do.
 * The finished partials of a row go down the output stream and fc_store adds them.
 * Requires BEATS_PER_ROW to be a multiple of FP_INTERLEAVE and >= it (true: >= 128). */
#define FP_INTERLEAVE 16
static inline float bits_to_float(uint32_t u) {
    union { uint32_t u; float f; } c;
    c.u = u;
    return c.f;
}
#endif

/* Signed 4-bit two's complement nibble -> int */
#if PREC_BITS == 4
static inline int nibble_to_int(uint32_t nib) { return (nib >= 8u) ? (int)nib - 16 : (int)nib; }
#endif

/* ---------------------------------------------------------------------------- */
static void fc_load(const beat_t* w, const x_t* x, hls::stream<x_t>& xs, hls::stream<beat_t>& ws,
                    int n, int port, int n_iter) {
    const int rows = fc_rows_of_port(n, port);
    const int beats_per_inf = rows * BEATS_PER_ROW(n);
    /* x goes through this process too: HLS allows only one reader per m_axi
     * bundle inside a dataflow region (HLS 200-1013). */
load_x:
    for (int i = 0; i < n; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 4096 max = 4096
#pragma HLS PIPELINE II = 1
        xs.write(x[i]);
    }
load_iters:
    for (int it = 0; it < n_iter; it++) {
#if ALT_ROWS
        /* Alternated rows: local row i is global row port + i*NPORTS, so w (which already
         * points at the port's first row) is a strided walk, one burst run per row. */
    load_rows:
        for (int i = 0; i < rows; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 1024 max = 4096
        load_row_beats:
            for (int j = 0; j < BEATS_PER_ROW(n); j++) {
#pragma HLS LOOP_TRIPCOUNT min = 128 max = 4096
#pragma HLS PIPELINE II = 1
                ws.write(w[(uint32_t)i * NPORTS * BEATS_PER_ROW(n) + j]);
            }
        }
#else
    load_beats:
        for (int i = 0; i < beats_per_inf; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 133120 max = 4194304
#pragma HLS PIPELINE II = 1
            ws.write(w[i]); /* sequential -> HLS issues back-to-back bursts */
        }
#endif
    }
}

/* ---------------------------------------------------------------------------- */
static void fc_compute(hls::stream<x_t>& xs, hls::stream<beat_t>& ws, hls::stream<y_t>& ys, int n, int port, int n_iter) {
    const int rows = fc_rows_of_port(n, port);
    const int beats_per_row = BEATS_PER_ROW(n);
    const int beats_per_inf = rows * beats_per_row;
    const uint16_t last_b = (uint16_t)(beats_per_row - 1); /* compared at 16 bits */

    /* Activations stay on chip; cyclic partition so every lane reads its own bank. */
    x_t xl[N_MAX];
#pragma HLS ARRAY_PARTITION variable = xl cyclic factor = LANES
keep_x:
    for (int i = 0; i < n; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 4096 max = 4096
#pragma HLS PIPELINE II = 1
        xl[i] = xs.read();
    }

compute_iters:
    for (int it = 0; it < n_iter; it++) {
        /* Beat index inside the current row. 16 bits, not int: the largest row is
         * fp32 on a 4-byte port, 4096 beats, so 12 bits suffice. This counter is a
         * one-cycle recurrence (compare, add, wrap) and was the critical path at a
         * 3.3 ns target with a 32-bit add (HLS 200-1016, 2.742 ns vs a 2.409 ns
         * budget, 2026-11-17); a 16-bit add halves the carry chain. */
        uint16_t b = 0;
#if PREC_BITS == 32
        float part[FP_INTERLEAVE];
        const uint16_t tail_b = (uint16_t)(beats_per_row - FP_INTERLEAVE); /* first of the last FP_INTERLEAVE beats */
#else
        int64_t acc = 0;
#if PREC_BITS == 4
        uint8_t sc[SCALE_BYTES];
#pragma HLS ARRAY_PARTITION variable = sc complete
        int32_t gacc = 0;
#endif
#endif

    compute_beats:
        for (int i = 0; i < beats_per_inf; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 133120 max = 4194304
#pragma HLS PIPELINE II = 1
            const beat_t bt = ws.read();
            const bool last = (b == last_b);

#if PREC_BITS == 32
            /* LANES fp32 weights, k = b*LANES + l */
#pragma HLS DEPENDENCE variable = part type = inter direction = RAW distance = FP_INTERLEAVE dependent = true
            float s = 0.0f;
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                s += bits_to_float(bt.w[l]) * xl[b * LANES + l];
            }
            /* partial (b mod FP_INTERLEAVE) absorbs this beat; in the first FP_INTERLEAVE beats of a
             * row it starts from zero; in the last FP_INTERLEAVE beats it is finished and
             * leaves for fc_store */
            const uint8_t pi = (uint8_t)(b & (FP_INTERLEAVE - 1));
            const float head = (b < FP_INTERLEAVE) ? 0.0f : part[pi];
            const float nw = head + s;
            part[pi] = nw;
            if (b >= tail_b) ys.write(nw);
            (void)last;

#elif PREC_BITS == 16
            int32_t s = 0;
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                const int16_t q = (int16_t)(bt.w[l / 2] >> (16 * (l % 2)));
                s += (int32_t)q * (int32_t)xl[b * LANES + l];
            }
            acc += s;
            if (last) {
                ys.write(acc);
                acc = 0;
            }

#elif PREC_BITS == 8
            int32_t s = 0;
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                const int8_t q = (int8_t)(bt.w[l / 4] >> (8 * (l % 4)));
                s += (int32_t)q * (int32_t)xl[b * LANES + l];
            }
            acc += s;
            if (last) {
                ys.write(acc);
                acc = 0;
            }

#else /* PREC_BITS == 4 */
            if (b < SCALE_BEATS) {
                /* row header: 32 uint8 group scales */
                for (int i2 = 0; i2 < WORDS_PER_BEAT; i2++) {
#pragma HLS UNROLL
                    for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
                        sc[(b * WORDS_PER_BEAT + i2) * 4 + j] = (uint8_t)(bt.w[i2] >> (8 * j));
                    }
                }
            } else {
                const int db = b - SCALE_BEATS; /* data beat index in the row */
                int32_t s = 0;
                for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                    const uint32_t nib = (bt.w[l / 8] >> (4 * (l % 8))) & 0xFu;
                    s += nibble_to_int(nib) * (int32_t)xl[db * LANES + l];
                }
                gacc += s;
                if (((db + 1) % GROUP_BEATS) == 0) { /* last beat of a group of 128 */
                    acc += (int64_t)sc[db / GROUP_BEATS] * (int64_t)gacc;
                    gacc = 0;
                }
            }
            if (last) {
                ys.write(acc);
                acc = 0;
            }
#endif
            b = last ? 0 : b + 1;
        }
    }
}

/* ---------------------------------------------------------------------------- */
static void fc_store(hls::stream<y_t>& ys, y_t* y, int n, int port, int n_iter) {
    /* Row counter at 16 bits (rows <= 4096). With NPORTS = 2, HLS flattens the second
       engine's store loops, and a 32-bit counter compare + add became the critical path
       at a 3.3 ns target (HLS 200-1016, 3.378 ns estimated). Same fix as the beat counter. */
    const uint16_t rows = (uint16_t)fc_rows_of_port(n, port);
store_iters:
    for (int it = 0; it < n_iter; it++) {
    store_rows:
        for (uint16_t r = 0; r < rows; r++) {
#pragma HLS LOOP_TRIPCOUNT min = 1024 max = 4096
#if PREC_BITS == 32
#pragma HLS PIPELINE II = FP_INTERLEAVE
#else
#pragma HLS PIPELINE II = 1
#endif
            /* Keep the two loops separate: flattened, the row counter's compare, wrap select
               and add sit in one cycle (2.941 ns estimated at 3.3 ns, 16-bit counter). The
               pipeline refill this costs is ~72 cycles per inference, under 0.01% at n = 4096. */
#pragma HLS LOOP_FLATTEN off
#if PREC_BITS == 32
            /* fp32: the row arrives as FP_INTERLEAVE partial sums (see fc_compute); add them
               as a tree. One row per FP_INTERLEAVE cycles here, against 1024 beats per row upstream. */
            float pt[FP_INTERLEAVE];
            for (int k = 0; k < FP_INTERLEAVE; k++) {
#pragma HLS UNROLL
                pt[k] = ys.read();
            }
            for (int wdt = FP_INTERLEAVE; wdt > 1; wdt /= 2) {
#pragma HLS UNROLL
                for (int k = 0; k < wdt / 2; k++) {
#pragma HLS UNROLL
                    pt[k] = pt[2 * k] + pt[2 * k + 1];
                }
            }
            y[(uint32_t)r * (ALT_ROWS ? NPORTS : 1)] = pt[0];
#else
            y[(uint32_t)r * (ALT_ROWS ? NPORTS : 1)] = ys.read(); /* y points at the port's first row */
#endif
        }
    }
}

/* One port engine: load -> compute -> store through FIFOs. */
static void fc_engine(const beat_t* w, const x_t* x, y_t* y, int n, int port, int n_iter) {
#pragma HLS DATAFLOW
    hls::stream<x_t> xs("xs");
#pragma HLS STREAM variable = xs depth = 64
    hls::stream<beat_t> ws("ws");
#pragma HLS STREAM variable = ws depth = 64
    hls::stream<y_t> ys("ys");
#pragma HLS STREAM variable = ys depth = 16
    fc_load(w, x, xs, ws, n, port, n_iter);
    fc_compute(xs, ws, ys, n, port, n_iter);
    fc_store(ys, y, n, port, n_iter);
}

/* ---------------------------------------------------------------------------- */
extern "C" {

void krnl_fc(FC_KERNEL_ARGS) {
    /* One bundle (= one PS HP port after linking, see fc-link.cfg) per engine.
     * Burst settings are a fixed default of the study, not a design knob.
     * The struct port beat_t is aggregated to PORT_BYTES*8 bits by default; an
     * explicit AGGREGATE compact=bit pragma is rejected on m_axi (HLS 214-288).
     * On a 32-bit port, y (64-bit for the integer formats) gets its own bundle gmemy<p>:
     * sharing gmem<p> made the whole bundle 64 bits wide and HLS then read the 32-bit
     * weights without bursts (board 2026-12-01: 156 ms per inference, 0.107 GB/s, one word
     * per 11 cycles). Link gmemy<p> to the same DRAM port as gmem<p>. */
#pragma HLS INTERFACE m_axi port = w0 bundle = gmem0 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x0 bundle = gmem0
#if PORT_BYTES < 8
#pragma HLS INTERFACE m_axi port = y0 bundle = gmemy0
#else
#pragma HLS INTERFACE m_axi port = y0 bundle = gmem0
#endif
#if NPORTS >= 2
#pragma HLS INTERFACE m_axi port = w1 bundle = gmem1 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x1 bundle = gmem1
#if PORT_BYTES < 8
#pragma HLS INTERFACE m_axi port = y1 bundle = gmemy1
#else
#pragma HLS INTERFACE m_axi port = y1 bundle = gmem1
#endif
#endif
#if NPORTS >= 3
#pragma HLS INTERFACE m_axi port = w2 bundle = gmem2 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x2 bundle = gmem2
#if PORT_BYTES < 8
#pragma HLS INTERFACE m_axi port = y2 bundle = gmemy2
#else
#pragma HLS INTERFACE m_axi port = y2 bundle = gmem2
#endif
#endif
#if NPORTS >= 4
#pragma HLS INTERFACE m_axi port = w3 bundle = gmem3 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x3 bundle = gmem3
#if PORT_BYTES < 8
#pragma HLS INTERFACE m_axi port = y3 bundle = gmemy3
#else
#pragma HLS INTERFACE m_axi port = y3 bundle = gmem3
#endif
#endif

#pragma HLS DATAFLOW
    fc_engine(w0, x0, y0, n, 0, n_iter);
#if NPORTS >= 2
    fc_engine(w1, x1, y1, n, 1, n_iter);
#endif
#if NPORTS >= 3
    fc_engine(w2, x2, y2, n, 2, n_iter);
#endif
#if NPORTS >= 4
    fc_engine(w3, x3, y3, n, 3, n_iter);
#endif
}

}
