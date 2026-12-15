/*
 * ARM cores read the weights while the kernel runs (competing traffic).
 *
 * fc_concurrent_call() starts `threads` ARM reader threads, calls start_kernel(), calls
 * wait_kernel() (which must return when the kernel is done), and reports how many bytes
 * the ARM threads read inside that window.  The kernel's own bytes come from the caller.
 * No OpenCL here, so the logic builds and runs on a laptop with a fake kernel
 * (fc_concurrent_test.cpp); on the board fc_host passes enqueueTask / finish.
 *
 * What the ARM threads do: loop fc_ref_rows over their share of the stream, the same job
 * as the ARM baseline, in chunks of CHUNK_ROWS rows.  The stream is the host's own copy of
 * the weights (16 MB at int8, far larger than the A53 caches), so every pass goes to DRAM.
 * Bytes are counted per finished chunk; the counter is read the moment the kernel is done,
 * so the error is under one chunk per thread (256 KB at int8 against about 1.6 GB per call).
 */
#pragma once
#include "fc_params.h"
#include "fc_ref.h"
#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>

#define CONC_CHUNK_ROWS 64

struct fc_conc_result {
    double seconds;     /* wall time from just before start_kernel() to wait_kernel() returning */
    double arm_bytes;   /* bytes the ARM threads finished reading inside that window */
};

static inline fc_conc_result fc_concurrent_call(const std::function<void()>& start_kernel,
                                                const std::function<void()>& wait_kernel,
                                                const uint8_t* stream, const x_t* x, int n, int threads) {
    typedef std::chrono::high_resolution_clock Clock;
    const size_t row_bytes = (size_t)ROW_BYTES(n);
    std::atomic<bool> go(false), stop(false);
    std::atomic<unsigned long long> bytes(0);
    std::vector<std::thread> pool;
    const int rpt = (n + threads - 1) / threads;
    for (int t = 0; t < threads; t++) {
        const int r0 = t * rpt, r1 = (r0 + rpt < n) ? r0 + rpt : n;
        if (r0 >= r1) break;
        pool.emplace_back([&, r0, r1]() {
            std::vector<y_t> sink(n);              /* private output, no sharing between threads */
            while (!go.load()) { }                 /* start together with the kernel */
            while (!stop.load()) {
                for (int r = r0; r < r1 && !stop.load(); r += CONC_CHUNK_ROWS) {
                    const int re = (r + CONC_CHUNK_ROWS < r1) ? r + CONC_CHUNK_ROWS : r1;
                    fc_ref_rows(stream, x, sink.data(), n, r, re);
                    bytes.fetch_add((unsigned long long)(re - r) * row_bytes);
                }
            }
        });
    }
    go.store(true);
    Clock::time_point t0 = Clock::now();
    start_kernel();
    wait_kernel();
    Clock::time_point t1 = Clock::now();
    const double counted = (double)bytes.load();   /* read at the kernel's end, before the threads stop */
    stop.store(true);
    for (auto& th : pool) th.join();
    fc_conc_result res;
    res.seconds = std::chrono::duration<double>(t1 - t0).count();
    res.arm_bytes = counted;
    return res;
}
