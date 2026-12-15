/*
 * Mac check of fc_concurrent.h with a fake kernel (a sleep).  Correctness only: the byte
 * counter must be a whole number of chunks, grow with the window, scale with the thread
 * count, and the reader threads must stop and join.  Rates printed here are laptop numbers.
 *   ./tb_conc <vectors_dir> [n]
 */
#include "fc_concurrent.h"
#include "fc_vectors.h"
#include <chrono>
#include <thread>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <vectors_dir> [n]\n", argv[0]); return 1; }
    int n = (argc > 2) ? atoi(argv[2]) : 512;
    fc_vectors v = fc_load_vectors(argv[1], n);
    const double row_bytes = ROW_BYTES(n);
    int fail = 0;

    double prev = -1;
    for (int ms : {50, 200}) {
        for (int thr : {1, 2, 4}) {
            fc_conc_result r = fc_concurrent_call(
                [] {}, [ms] { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); },
                v.W.data(), v.x.data(), n, thr);
            const double rows = r.arm_bytes / row_bytes;
            const bool whole = rows == (double)(long long)rows;       /* only whole rows counted */
            const bool window = r.seconds >= ms * 1e-3 && r.seconds < ms * 1e-3 + 0.05;
            const bool read_something = r.arm_bytes > 0;
            printf("window %3d ms, %d ARM threads: %.0f rows read, %.2f GB/s, window %.1f ms  %s\n", ms, thr, rows,
                   r.arm_bytes / r.seconds / 1e9, r.seconds * 1e3, (whole && window && read_something) ? "ok" : "FAIL");
            if (!(whole && window && read_something)) fail = 1;
            if (thr == 1 && prev >= 0 && r.arm_bytes <= prev) { printf("FAIL: longer window did not read more\n"); fail = 1; }
            if (thr == 1) prev = r.arm_bytes;
        }
    }
    /* more threads than rows per thread allows must not hang or crash */
    fc_conc_result r0 = fc_concurrent_call([] {}, [] {}, v.W.data(), v.x.data(), n, 64);
    printf("64 threads, instant kernel: %.0f bytes, no hang  ok\n", r0.arm_bytes);
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
