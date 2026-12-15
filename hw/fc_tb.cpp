/*
 * Laptop testbench for krnl_fc: runs the kernel as plain C++ on the vectors
 * from sw/fc_ref.py and checks it against the C++ reference and the fp64 truth.
 * This is the functional (not performant) implementation of the hardware.
 *
 *   ./tb <vectors_dir> [n] [n_iter]
 */
#include "fc_params.h"
#include "fc_ref.h"
#include "fc_vectors.h"
#include <chrono>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <vectors_dir> [n] [n_iter]\n", argv[0]); return 1; }
    std::string dir = argv[1];
    int n = (argc > 2) ? atoi(argv[2]) : 4096;
    int n_iter = (argc > 3) ? atoi(argv[3]) : 1;
    if (n % LANES || n % GROUP) { fprintf(stderr, "n must be a multiple of %d\n", LANES > GROUP ? LANES : GROUP); return 1; }

    fc_vectors v = fc_load_vectors(dir, n);
    const size_t row_bytes = ROW_BYTES(n);
#if RD_ONLY
    for (int p = 0; p < NPORTS; p++) {
        int rows = fc_rows_of_port(n, p), a = RD_ROW_STRIDE, b = rows;
        while (b) { int t = a % b; a = b; b = t; }
        if (RD_ROW_STRIDE >= rows || a != 1) {
            fprintf(stderr, "RD_ROW_STRIDE=%d must be < and coprime with the %d rows of port %d\n", RD_ROW_STRIDE, rows, p);
            return 1;
        }
    }
    /* the kernel reads from w + RD_BEAT_OFFSET beats: place the weights at that byte offset */
    std::vector<uint8_t> wpad((size_t)RD_BEAT_OFFSET * PORT_BYTES + v.W.size());
    memcpy(wpad.data() + (size_t)RD_BEAT_OFFSET * PORT_BYTES, v.W.data(), v.W.size());
    const uint8_t* wbase = wpad.data();
#else
    const uint8_t* wbase = v.W.data();
#endif

    /* port slices: contiguous row blocks of the one weight stream */
    const beat_t* wp[4] = {nullptr, nullptr, nullptr, nullptr};
    std::vector<y_t> out(n, 0);
    y_t* yp[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int p = 0; p < NPORTS; p++) {
        wp[p] = (const beat_t*)(wbase + (size_t)fc_row_offset(n, p) * row_bytes);
        yp[p] = out.data() + fc_row_offset(n, p);
    }
    const x_t* x = v.x.data();

    auto t0 = std::chrono::high_resolution_clock::now();
#if NPORTS == 1
    krnl_fc(wp[0], x, yp[0], n, n_iter);
#elif NPORTS == 2
    krnl_fc(wp[0], x, yp[0], wp[1], x, yp[1], n, n_iter);
#elif NPORTS == 3
    krnl_fc(wp[0], x, yp[0], wp[1], x, yp[1], wp[2], x, yp[2], n, n_iter);
#else
    krnl_fc(wp[0], x, yp[0], wp[1], x, yp[1], wp[2], x, yp[2], wp[3], x, yp[3], n, n_iter);
#endif
    auto t1 = std::chrono::high_resolution_clock::now();

    /* reference on the same stream */
    std::vector<y_t> ref(n, 0);
    fc_ref(v.W.data(), x, ref.data(), n, 1);
    auto t2 = std::chrono::high_resolution_clock::now();

    int bad_vs_ref = fc_count_mismatches(v, out.data(), ref.data());
    int bad_vs_py = 0;
#if PREC_BITS != 32 && !RD_ONLY
    for (int r = 0; r < n; r++) if (out[r] != v.raw[r]) bad_vs_py++;
#endif
    double err = RD_ONLY ? 0.0 : fc_rel_l2(v, out.data());  /* a checksum has no error vs the fp64 layer */

    double tk = std::chrono::duration<double>(t1 - t0).count() / n_iter;
    double tr = std::chrono::duration<double>(t2 - t1).count();
    printf("krnl_fc %-5s NPORTS=%d PORT_BYTES=%2d LANES=%2d ALT_ROWS=%d%s n=%d: ", fc_fmt_name(), NPORTS, PORT_BYTES, LANES, ALT_ROWS,
           RD_ONLY ? " RD_ONLY" : "", n);
    printf("mismatch vs C++ ref %d, vs python %d, rel L2 err vs fp64 %.3e, "
           "kernel-model %.3f ms/inf, C++ ref %.3f ms  %s\n",
           bad_vs_ref, bad_vs_py, err, tk * 1e3, tr * 1e3,
           (bad_vs_ref == 0 && bad_vs_py == 0) ? "PASS" : "FAIL");
    return (bad_vs_ref == 0 && bad_vs_py == 0) ? 0 : 1;
}
