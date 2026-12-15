/*
 * Compute-free read probe.  Same top-level function name
 * (krnl_fc), the same arguments and the same port structure as krnl_fc.cpp, so fc_host,
 * fc-link.cfg and run_point.sh work unchanged; only the xclbin differs.
 *
 * What it does: every engine streams its whole row block from DRAM exactly as krnl_fc does,
 * but instead of multiplying it adds the 32-bit words of each row and writes one checksum
 * per row, (sum of words) & 0xFFFFFF.  No multiplier, no x buffer, no unpacking: if this
 * probe also stops at 2.33 GB/s the limit is the memory path, not the compute pipeline.
 * Because every word feeds the checksum, HLS cannot drop any read.  The checksum is exact in
 * float too (below 2^24), so the host's normal output check works for every PREC_BITS;
 * fc_ref.cpp computes the same checksum when RD_ONLY is set.
 *
 * Read patterns (fc_params.h):
 *   RD_ROW_STRIDE = S   rows are read in the order k*S mod rows, one contiguous run of
 *                       ROW_BYTES per row, so consecutive requests jump S rows.
 *                       S = 1 is one flat stream, bursts never end at a row boundary.
 *   RD_BEAT_OFFSET = B  the base address shifts by B beats (alignment).
 * x is not read; its port stays in the signature only so the host and link config match.
 */
#include "fc_params.h"
#if !RD_ONLY
#error "krnl_rd.cpp is the read-only probe: build it with RD_ONLY=1"
#endif

#if defined(__has_include)
#if __has_include(<hls_stream.h>)
#include <hls_stream.h>
#else
#include "hls_stream_stub.h"
#endif
#else
#include <hls_stream.h>
#endif

#define RD_MASK 0xFFFFFFu

static void rd_load(const beat_t* w, hls::stream<beat_t>& ws, int n, int port, int n_iter) {
    const int rows = fc_rows_of_port(n, port);
    const beat_t* wb = w + RD_BEAT_OFFSET;
load_iters:
    for (int it = 0; it < n_iter; it++) {
#if RD_ROW_STRIDE == 1
    load_beats:
        for (int i = 0; i < rows * BEATS_PER_ROW(n); i++) {
#pragma HLS LOOP_TRIPCOUNT min = 133120 max = 4194304
#pragma HLS PIPELINE II = 1
            ws.write(wb[i]);
        }
#else
        int row = 0;
    load_rows:
        for (int k = 0; k < rows; k++) {
#pragma HLS LOOP_TRIPCOUNT min = 1024 max = 4096
        load_row_beats:
            for (int j = 0; j < BEATS_PER_ROW(n); j++) {
#pragma HLS LOOP_TRIPCOUNT min = 128 max = 4096
#pragma HLS PIPELINE II = 1
                ws.write(wb[(size_t)row * BEATS_PER_ROW(n) + j]);
            }
            row += RD_ROW_STRIDE;
            if (row >= rows) row -= rows; /* S < rows */
        }
#endif
    }
}

static void rd_sum(hls::stream<beat_t>& ws, hls::stream<uint32_t>& cs, int n, int port, int n_iter) {
    const int rows = fc_rows_of_port(n, port);
    const uint16_t last_b = (uint16_t)(BEATS_PER_ROW(n) - 1); /* 16-bit beat counter, as in krnl_fc */
    uint16_t b = 0;
    uint32_t acc = 0;
sum_iters:
    for (int it = 0; it < n_iter; it++) {
    sum_beats:
        for (int i = 0; i < rows * BEATS_PER_ROW(n); i++) {
#pragma HLS LOOP_TRIPCOUNT min = 133120 max = 4194304
#pragma HLS PIPELINE II = 1
            const beat_t bt = ws.read();
            uint32_t s = 0;
            for (int k = 0; k < WORDS_PER_BEAT; k++) {
#pragma HLS UNROLL
                s += bt.w[k];
            }
            acc += s;
            if (b == last_b) {
                cs.write(acc & RD_MASK);
                acc = 0;
                b = 0;
            } else {
                b++;
            }
        }
    }
}

static void rd_store(hls::stream<uint32_t>& cs, y_t* y, int n, int port, int n_iter) {
    const uint16_t rows = (uint16_t)fc_rows_of_port(n, port);
store_iters:
    for (int it = 0; it < n_iter; it++) {
        uint16_t row = 0;
        (void)row;
    store_rows:
        for (uint16_t k = 0; k < rows; k++) {
#pragma HLS LOOP_TRIPCOUNT min = 1024 max = 4096
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN off
#if RD_ROW_STRIDE == 1
            /* Plain order: index by the loop counter. The wrap-around below (add, compare,
               subtract, then the address) missed 3.3 ns in C synthesis (291.55 MHz estimated). */
            y[k] = (y_t)cs.read();
#else
            y[row] = (y_t)cs.read(); /* checksum of the row that was loaded k-th */
            row += RD_ROW_STRIDE;
            if (row >= rows) row -= rows; /* S < rows */
#endif
        }
    }
}

static void rd_engine(const beat_t* w, y_t* y, int n, int port, int n_iter) {
#pragma HLS DATAFLOW
    hls::stream<beat_t> ws("ws");
#pragma HLS STREAM variable = ws depth = 64
    hls::stream<uint32_t> cs("cs");
#pragma HLS STREAM variable = cs depth = 16
    rd_load(w, ws, n, port, n_iter);
    rd_sum(ws, cs, n, port, n_iter);
    rd_store(cs, y, n, port, n_iter);
}

extern "C" {

void krnl_fc(FC_KERNEL_ARGS) {
#pragma HLS INTERFACE m_axi port = w0 bundle = gmem0 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x0 bundle = gmem0
#pragma HLS INTERFACE m_axi port = y0 bundle = gmem0
#if NPORTS >= 2
#pragma HLS INTERFACE m_axi port = w1 bundle = gmem1 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x1 bundle = gmem1
#pragma HLS INTERFACE m_axi port = y1 bundle = gmem1
#endif
#if NPORTS >= 3
#pragma HLS INTERFACE m_axi port = w2 bundle = gmem2 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x2 bundle = gmem2
#pragma HLS INTERFACE m_axi port = y2 bundle = gmem2
#endif
#if NPORTS >= 4
#pragma HLS INTERFACE m_axi port = w3 bundle = gmem3 max_read_burst_length = AXI_BURST num_read_outstanding = AXI_OUTSTANDING
#pragma HLS INTERFACE m_axi port = x3 bundle = gmem3
#pragma HLS INTERFACE m_axi port = y3 bundle = gmem3
#endif
    (void)x0;
#if NPORTS >= 2
    (void)x1;
#endif
#if NPORTS >= 3
    (void)x2;
#endif
#if NPORTS >= 4
    (void)x3;
#endif

#pragma HLS DATAFLOW
    rd_engine(w0, y0, n, 0, n_iter);
#if NPORTS >= 2
    rd_engine(w1, y1, n, 1, n_iter);
#endif
#if NPORTS >= 3
    rd_engine(w2, y2, n, 2, n_iter);
#endif
#if NPORTS >= 4
    rd_engine(w3, y3, n, 3, n_iter);
#endif
}

}
