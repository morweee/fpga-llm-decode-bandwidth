/*
 * Board host for krnl_fc (Ultra96-V2, Vitis 2023.2, OpenCL C++ API).
 *
 *   fc_host <xclbin> <vectors_dir> [n=4096] [n_iter=100] [n_calls=20] [arm_threads=1] [arm_concurrent=0]
 *
 * arm_concurrent=1 adds a second phase after the normal timing: n_calls more kernel
 * calls with arm_threads ARM reader threads running the whole time, to see whether the kernel and
 * the ARM share one DRAM ceiling.  The normal metric above is measured first and is unchanged.
 *
 * Metric procedure:
 *   - weights already in DRAM in the design's storage format (migrated once),
 *   - one warm-up kernel call, then n_calls timed calls,
 *   - each call runs n_iter inferences back to back inside the kernel; the timer
 *     stops after q.finish(); latency = call time / n_iter,
 *   - the metric is the median over the n_calls latencies,
 *   - the FPGA output is checked bit exactly (int) or to 1e-4 (fp32) against the
 *     C++ reference and its relative L2 error against the fp64 truth is printed,
 *   - the same layer is timed on the ARM (fc_ref, same packed data) as the baseline.
 *
 * Build with -DPREC_BITS -DNPORTS -DPORT_BYTES matching the xclbin.  Buffers are
 * one per kernel argument so that each port's rows can live on its own HP port.
 *
 * ALT_ROWS=1 (alternated rows): the weights stay in natural row order in ONE shared
 * buffer.  Port p's weight argument is a sub-buffer starting at row p, and the kernel walks it
 * with stride NPORTS rows, so the ports read neighbouring rows at the same time.  Each port
 * gets its own y buffer of n entries (a 4-byte offset into a shared y is not a legal
 * sub-buffer origin); the kernel writes y[i*NPORTS] and the host gathers row p + i*NPORTS.
 * Not yet run on the board: XRT may reject the sub-buffers (alignment or bank).
 */
#define OCL_CHECK(error, call)                                                                   \
    call;                                                                                        \
    if (error != CL_SUCCESS) {                                                                   \
        printf("%s:%d Error calling " #call ", error code is: %d\n", __FILE__, __LINE__, error); \
        exit(EXIT_FAILURE);                                                                      \
    }

#define CL_HPP_CL_1_2_DEFAULT_BUILD
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120
#define CL_HPP_ENABLE_PROGRAM_CONSTRUCTION_FROM_ARRAY_COMPATIBILITY 1
#include <CL/cl2.hpp>

#include "fc_params.h"
#include "fc_concurrent.h"
#include "fc_ref.h"
#include "fc_vectors.h"
#include <algorithm>
#include <cstring>
#include <chrono>
#include <fstream>
#include <iostream>

typedef std::chrono::high_resolution_clock Clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <xclbin> <vectors_dir> [n] [n_iter] [n_calls] [arm_threads] [arm_concurrent]" << std::endl;
        return EXIT_FAILURE;
    }
    std::string xclbinFilename = argv[1];
    std::string vec_dir = argv[2];
    int n = (argc > 3) ? atoi(argv[3]) : 4096;
    int n_iter = (argc > 4) ? atoi(argv[4]) : 100;
    int n_calls = (argc > 5) ? atoi(argv[5]) : 20;
    int arm_threads = (argc > 6) ? atoi(argv[6]) : 1;
    int arm_concurrent = (argc > 7) ? atoi(argv[7]) : 0;

    fc_vectors v = fc_load_vectors(vec_dir, n);
    const size_t row_bytes = ROW_BYTES(n);
    const int rpp = fc_rows_per_port(n);
    const size_t w_bytes = (size_t)n * row_bytes;
    printf("INFO: %s, NPORTS=%d, PORT_BYTES=%d, LANES=%d, n=%d, weight stream %zu bytes\n",
           fc_fmt_name(), NPORTS, PORT_BYTES, LANES, n, w_bytes);
#if RD_ONLY
    printf("INFO: read-only probe, row stride %d, base offset %d beats (%d bytes); the output is a checksum, not y\n",
           RD_ROW_STRIDE, RD_BEAT_OFFSET, RD_BEAT_OFFSET * PORT_BYTES);
#endif

    // ---- OpenCL setup --------------------------------------------------------
    std::vector<cl::Device> devices;
    cl_int err;
    cl::Context context;
    cl::CommandQueue q;
    cl::Kernel kernel;
    std::vector<cl::Platform> platforms;
    bool found_device = false;
    cl::Platform::get(&platforms);
    for (size_t i = 0; (i < platforms.size()) & (found_device == false); i++) {
        if (platforms[i].getInfo<CL_PLATFORM_NAME>() == "Xilinx") {
            devices.clear();
            platforms[i].getDevices(CL_DEVICE_TYPE_ACCELERATOR, &devices);
            if (devices.size()) { found_device = true; break; }
        }
    }
    if (!found_device) { std::cout << "Error: Unable to find Target Device" << std::endl; return EXIT_FAILURE; }

    std::ifstream bin_file(xclbinFilename, std::ifstream::binary);
    if (!bin_file) { printf("ERROR: %s xclbin not available\n", xclbinFilename.c_str()); return EXIT_FAILURE; }
    bin_file.seekg(0, bin_file.end);
    unsigned nb = bin_file.tellg();
    bin_file.seekg(0, bin_file.beg);
    char* buf = new char[nb];
    bin_file.read(buf, nb);
    cl::Program::Binaries bins;
    bins.push_back({buf, nb});
    bool valid_device = false;
    for (unsigned i = 0; i < devices.size(); i++) {
        OCL_CHECK(err, context = cl::Context(devices[i], nullptr, nullptr, nullptr, &err));
        OCL_CHECK(err, q = cl::CommandQueue(context, devices[i], CL_QUEUE_PROFILING_ENABLE, &err));
        cl::Program program(context, {devices[i]}, bins, nullptr, &err);
        if (err == CL_SUCCESS) {
            OCL_CHECK(err, kernel = cl::Kernel(program, "krnl_fc", &err));
            valid_device = true;
            break;
        }
    }
    if (!valid_device) { std::cout << "Failed to program any device, exit!\n"; return EXIT_FAILURE; }

    // ---- Buffers: per port a weight slice, the shared x, an output slice -------
    std::vector<cl::Buffer> buf_w, buf_x, buf_y;
    std::vector<cl::Memory> inputs;
    std::vector<cl::Memory> outputs;
    std::vector<y_t*> ptr_y(NPORTS);
    int narg = 0;
#if ALT_ROWS
    // One buffer holds all weights in natural row order; bind it to argument 0 first so XRT
    // allocates it in that argument's bank, then fill it once.
    cl::Buffer buf_wall;
    OCL_CHECK(err, buf_wall = cl::Buffer(context, CL_MEM_READ_ONLY, w_bytes, nullptr, &err));
    OCL_CHECK(err, err = kernel.setArg(0, buf_wall));
    {
        uint8_t* pall;
        OCL_CHECK(err, pall = (uint8_t*)q.enqueueMapBuffer(buf_wall, CL_TRUE, CL_MAP_WRITE, 0, w_bytes, NULL, NULL, &err));
        memcpy(pall, v.W.data(), w_bytes);
        OCL_CHECK(err, err = q.enqueueUnmapMemObject(buf_wall, pall));
    }
    inputs.push_back(buf_wall);
#endif
    for (int p = 0; p < NPORTS; p++) {
        int rows = fc_rows_of_port(n, p);
        size_t wb = (size_t)rows * row_bytes;
#if ALT_ROWS
        const size_t yb = (size_t)n * sizeof(y_t); /* kernel writes y[i*NPORTS], i < rows */
        const size_t w_origin = (size_t)fc_row_offset(n, p) * row_bytes;
        cl_buffer_region w_region = {w_origin, w_bytes - w_origin};
        OCL_CHECK(err, buf_w.emplace_back(buf_wall.createSubBuffer(CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &w_region, &err)));
        OCL_CHECK(err, buf_x.emplace_back(context, CL_MEM_READ_ONLY, (size_t)n * sizeof(x_t), nullptr, &err));
        OCL_CHECK(err, buf_y.emplace_back(context, CL_MEM_WRITE_ONLY, yb, nullptr, &err));
        OCL_CHECK(err, err = kernel.setArg(narg++, buf_w[p]));
        OCL_CHECK(err, err = kernel.setArg(narg++, buf_x[p]));
        OCL_CHECK(err, err = kernel.setArg(narg++, buf_y[p]));
        x_t* px;
        OCL_CHECK(err, px = (x_t*)q.enqueueMapBuffer(buf_x[p], CL_TRUE, CL_MAP_WRITE, 0, (size_t)n * sizeof(x_t), NULL, NULL, &err));
        OCL_CHECK(err, ptr_y[p] = (y_t*)q.enqueueMapBuffer(buf_y[p], CL_TRUE, CL_MAP_READ, 0, yb, NULL, NULL, &err));
        memcpy(px, v.x.data(), (size_t)n * sizeof(x_t));
        OCL_CHECK(err, err = q.enqueueUnmapMemObject(buf_x[p], px));
        inputs.push_back(buf_x[p]);
        outputs.push_back(buf_y[p]);
        (void)wb;
#else
        // RD_BEAT_OFFSET (read-only probe): the kernel reads from w + offset, so the
        // buffer carries the same number of pad bytes in front of the weights (0 for krnl_fc).
        const size_t pad = (size_t)RD_BEAT_OFFSET * PORT_BYTES;
        OCL_CHECK(err, buf_w.emplace_back(context, CL_MEM_READ_ONLY, pad + wb, nullptr, &err));
        OCL_CHECK(err, buf_x.emplace_back(context, CL_MEM_READ_ONLY, (size_t)n * sizeof(x_t), nullptr, &err));
        OCL_CHECK(err, buf_y.emplace_back(context, CL_MEM_WRITE_ONLY, (size_t)rows * sizeof(y_t), nullptr, &err));
        // Bind each buffer to its kernel argument BEFORE the first map: XRT then
        // allocates it in the bank that the xclbin connects to that argument
        // (gmemN -> HPN).  Mapping first made XRT guess a default bank, which
        // worked for HP0+HP1 but failed with "Cannot allocate buffer at unknown
        // memory index" for HP0+HP2 (2026-10-25).
        OCL_CHECK(err, err = kernel.setArg(narg++, buf_w[p]));
        OCL_CHECK(err, err = kernel.setArg(narg++, buf_x[p]));
        OCL_CHECK(err, err = kernel.setArg(narg++, buf_y[p]));
        uint8_t* pw;
        x_t* px;
        OCL_CHECK(err, pw = (uint8_t*)q.enqueueMapBuffer(buf_w[p], CL_TRUE, CL_MAP_WRITE, 0, pad + wb, NULL, NULL, &err));
        OCL_CHECK(err, px = (x_t*)q.enqueueMapBuffer(buf_x[p], CL_TRUE, CL_MAP_WRITE, 0, (size_t)n * sizeof(x_t), NULL, NULL, &err));
        OCL_CHECK(err, ptr_y[p] = (y_t*)q.enqueueMapBuffer(buf_y[p], CL_TRUE, CL_MAP_READ, 0, (size_t)rows * sizeof(y_t), NULL, NULL, &err));
        memcpy(pw + pad, v.W.data() + (size_t)p * rpp * row_bytes, wb);
        memcpy(px, v.x.data(), (size_t)n * sizeof(x_t));
        OCL_CHECK(err, err = q.enqueueUnmapMemObject(buf_w[p], pw));
        OCL_CHECK(err, err = q.enqueueUnmapMemObject(buf_x[p], px));
        inputs.push_back(buf_w[p]);
        inputs.push_back(buf_x[p]);
        outputs.push_back(buf_y[p]);
#endif
    }
    OCL_CHECK(err, err = kernel.setArg(narg++, n));
    OCL_CHECK(err, err = kernel.setArg(narg++, n_iter));
    OCL_CHECK(err, err = q.finish());

    // Weights in DRAM before timing starts (shared DRAM: this is a cache flush, not a copy).
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects(inputs, 0));
    OCL_CHECK(err, err = q.finish());

    // ---- Warm-up, then n_calls timed calls -----------------------------------
    OCL_CHECK(err, err = q.enqueueTask(kernel));
    OCL_CHECK(err, err = q.finish());
    std::vector<double> lat;
    for (int c = 0; c < n_calls; c++) {
        Clock::time_point t0 = Clock::now();
        OCL_CHECK(err, err = q.enqueueTask(kernel));
        OCL_CHECK(err, err = q.finish());
        Clock::time_point t1 = Clock::now();
        lat.push_back(secs(t0, t1) / n_iter);
    }
    std::sort(lat.begin(), lat.end());
    double median = lat[lat.size() / 2];

    // one-inference call, to show the launch cost we are amortizing
    OCL_CHECK(err, err = kernel.setArg(narg - 1, 1));
    Clock::time_point s0 = Clock::now();
    OCL_CHECK(err, err = q.enqueueTask(kernel));
    OCL_CHECK(err, err = q.finish());
    double single = secs(s0, Clock::now());

    // ---- Kernel and ARM readers at the same time -----------------------------
    // Same kernel call as above, n_iter inferences, but ARM threads read the weights (the
    // host's own copy, same bytes per pass) until the kernel finishes.  Runs before the check
    // so the output verified below was produced under contention.
    std::vector<double> c_lat, c_arm_bw, c_sum_bw;
    if (arm_concurrent) {
        OCL_CHECK(err, err = kernel.setArg(narg - 1, n_iter));
        for (int c = 0; c < n_calls; c++) {
            fc_conc_result r = fc_concurrent_call(
                [&]() { OCL_CHECK(err, err = q.enqueueTask(kernel)); },
                [&]() { OCL_CHECK(err, err = q.finish()); },
                v.W.data(), v.x.data(), n, arm_threads);
            c_lat.push_back(r.seconds / n_iter);
            c_arm_bw.push_back(r.arm_bytes / r.seconds);
            c_sum_bw.push_back((double)w_bytes * n_iter / r.seconds + r.arm_bytes / r.seconds);
        }
        std::sort(c_lat.begin(), c_lat.end());
        std::sort(c_arm_bw.begin(), c_arm_bw.end());
        std::sort(c_sum_bw.begin(), c_sum_bw.end());
    }

    // ---- Check the result ---------------------------------------------------
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects(outputs, CL_MIGRATE_MEM_OBJECT_HOST));
    OCL_CHECK(err, err = q.finish());
    std::vector<y_t> out(n);
#if ALT_ROWS
    for (int p = 0; p < NPORTS; p++)
        for (int i = 0; i < fc_rows_of_port(n, p); i++) out[fc_global_row(n, p, i)] = ptr_y[p][(size_t)i * fc_row_step()];
#else
    for (int p = 0; p < NPORTS; p++) memcpy(out.data() + (size_t)p * rpp, ptr_y[p], (size_t)fc_rows_of_port(n, p) * sizeof(y_t));
#endif

    std::vector<y_t> ref(n);
    Clock::time_point a0 = Clock::now();
    fc_ref(v.W.data(), v.x.data(), ref.data(), n, arm_threads);
    double arm_t = secs(a0, Clock::now());
    // repeat a few times, take the best (ARM caches cannot hold the weights either)
    for (int c = 0; c < 4; c++) {
        Clock::time_point b0 = Clock::now();
        fc_ref(v.W.data(), v.x.data(), ref.data(), n, arm_threads);
        arm_t = std::min(arm_t, secs(b0, Clock::now()));
    }
    int bad = fc_count_mismatches(v, out.data(), ref.data());
    double err_l2 = fc_rel_l2(v, out.data());

    double bw = (double)w_bytes / median;
    printf("\nkrnl_fc %s NPORTS=%d PORT_BYTES=%d  n=%d  n_iter=%d  n_calls=%d\n", fc_fmt_name(), NPORTS, PORT_BYTES, n, n_iter, n_calls);
    printf("latency per inference   median %.6f ms  (min %.6f, max %.6f)\n", median * 1e3, lat.front() * 1e3, lat.back() * 1e3);
    printf("single-inference call   %.6f ms  (includes launch cost)\n", single * 1e3);
    printf("weight bytes per inf    %zu\n", w_bytes);
    printf("achieved bandwidth      %.4e bytes/s  (%.2f%% of 4.264e9 LPDDR4 peak, %.2f%% of %d x %.1e port limit)\n",
           bw, 100.0 * bw / 4.264e9, 100.0 * bw / (NPORTS * PORT_BYTES * 150e6), NPORTS, PORT_BYTES * 150e6);
    printf("ARM baseline (%d thr)    %.6f ms per inference, same packed data\n", arm_threads, arm_t * 1e3);
    if (arm_concurrent) {
        const size_t m = c_lat.size() / 2;
        printf("concurrent (%d ARM thr)  kernel median %.6f ms/inf (%.4e B/s), ARM %.4e B/s, kernel + ARM %.4e B/s\n",
               arm_threads, c_lat[m] * 1e3, (double)w_bytes / c_lat[m], c_arm_bw[m], c_sum_bw[m]);
        printf("concurrent range        kernel %.6f to %.6f ms/inf, sum %.4e to %.4e B/s\n",
               c_lat.front() * 1e3, c_lat.back() * 1e3, c_sum_bw.front(), c_sum_bw.back());
        printf("alone for comparison    kernel %.4e B/s, ARM (%d thr) %.4e B/s\n", bw, arm_threads, (double)w_bytes / arm_t);
    }
#if RD_ONLY
    (void)err_l2; /* the probe outputs a checksum, so an error against the fp64 layer means nothing */
    printf("check vs C++ reference  %d mismatches; rel L2 error vs fp64 truth n/a (read-only probe)\n", bad);
#else
    printf("check vs C++ reference  %d mismatches; rel L2 error vs fp64 truth %.3e\n", bad, err_l2);
#endif

    for (int p = 0; p < NPORTS; p++) { OCL_CHECK(err, err = q.enqueueUnmapMemObject(buf_y[p], ptr_y[p])); }
    OCL_CHECK(err, err = q.finish());
    std::cout << "TEST " << (bad ? "FAILED" : "PASSED") << std::endl;
    return bad ? EXIT_FAILURE : EXIT_SUCCESS;
}
