#pragma GCC optimize("O3")  /* ARM baseline must be optimized even in the IDE debug build */
#include "fc_ref.h"
#include <string.h>
#include <thread>
#include <vector>

void fc_ref_rows(const uint8_t* stream, const x_t* x, y_t* out, int n, int r0, int r1) {
    const size_t row_bytes = (size_t)ROW_BYTES(n);
    for (int r = r0; r < r1; r++) {
        const uint8_t* row = stream + (size_t)r * row_bytes;
#if RD_ONLY
        /* read-only probe (hw/krnl_rd.cpp): checksum of the row's 32-bit words, no multiply */
        {
            uint32_t acc = 0;
            for (size_t i = 0; i + 4 <= row_bytes; i += 4) {
                uint32_t wd;
                memcpy(&wd, row + i, 4);
                acc += wd;
            }
            out[r] = (y_t)(acc & 0xFFFFFFu);
            continue;
        }
#endif
#if PREC_BITS == 32
        const float* wf = (const float*)row;
        double acc = 0.0;          /* fp64 accumulate: the "true" fp32 layer */
        for (int k = 0; k < n; k++) acc += (double)wf[k] * (double)x[k];
        out[r] = (float)acc;
#elif PREC_BITS == 16
        const int16_t* wq = (const int16_t*)row;
        int64_t acc = 0;
        for (int k = 0; k < n; k++) acc += (int64_t)wq[k] * (int64_t)x[k];
        out[r] = acc;
#elif PREC_BITS == 8
        const int8_t* wq = (const int8_t*)row;
        int64_t acc = 0;
        for (int k = 0; k < n; k++) acc += (int64_t)wq[k] * (int64_t)x[k];
        out[r] = acc;
#else
        const uint8_t* sc = row;                 /* 32 group scales */
        const uint8_t* wq = row + SCALE_BYTES;   /* packed nibbles */
        int64_t acc = 0;
        for (int g = 0; g < n / GROUP; g++) {
            int32_t gacc = 0;
            for (int k = g * GROUP; k < (g + 1) * GROUP; k += 2) {
                uint8_t byte = wq[k / 2];
                int q0 = (byte & 0xF) >= 8 ? (int)(byte & 0xF) - 16 : (int)(byte & 0xF);
                int q1 = (byte >> 4) >= 8 ? (int)(byte >> 4) - 16 : (int)(byte >> 4);
                gacc += q0 * (int32_t)x[k] + q1 * (int32_t)x[k + 1];
            }
            acc += (int64_t)sc[g] * (int64_t)gacc;
        }
        out[r] = acc;
#endif
    }
}

void fc_ref(const uint8_t* stream, const x_t* x, y_t* out, int n, int threads) {
    if (threads <= 1) {
        fc_ref_rows(stream, x, out, n, 0, n);
        return;
    }
    std::vector<std::thread> pool;
    int rpt = (n + threads - 1) / threads;
    for (int t = 0; t < threads; t++) {
        int r0 = t * rpt, r1 = (r0 + rpt < n) ? r0 + rpt : n;
        if (r0 >= r1) break;
        pool.emplace_back(fc_ref_rows, stream, x, out, n, r0, r1);
    }
    for (auto& th : pool) th.join();
}
