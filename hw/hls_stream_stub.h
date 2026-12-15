/*
 * Minimal stand-in for Vitis HLS's <hls_stream.h> so krnl_fc.cpp compiles as plain
 * C++ on a machine without Vitis (the Mac).  Used only when the real header is
 * absent (see the __has_include test in krnl_fc.cpp).  Processes run one after the
 * other in software, so the FIFO simply grows; that is fine for a functional check.
 */
#pragma once
#include <deque>

namespace hls {
template <typename T>
class stream {
    std::deque<T> q;

  public:
    stream() {}
    explicit stream(const char*) {}
    void write(const T& v) { q.push_back(v); }
    T read() {
        T v = q.front();
        q.pop_front();
        return v;
    }
    bool empty() const { return q.empty(); }
    stream& operator<<(const T& v) { write(v); return *this; }
    stream& operator>>(T& v) { v = read(); return *this; }
};
}  // namespace hls
