#include <Accelerate/Accelerate.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <cstdio>
#include <vector>

static double now_s() {
    using clk = std::chrono::high_resolution_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static double gflops(int n, double elapsed) {
    return 2.0 * n * n * n / elapsed / 1e9;
}

template <typename T>
static void fill_random(T* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        p[i] = static_cast<T>(rand()) / RAND_MAX;
}

template <typename T>
static void matmul(const T* A, const T* B, T* C, int n);

template <>
void matmul<float>(const float* A, const float* B, float* C, int n) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
}

template <>
void matmul<double>(const double* A, const double* B, double* C, int n) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n, 1.0, A, n, B, n, 0.0, C, n);
}

template <typename T>
static std::pair<double, double> benchmark(int n, int trials) {
    size_t sz = (size_t)n * n;
    std::vector<T> A(sz), B(sz), C(sz);
    fill_random(A.data(), sz);
    fill_random(B.data(), sz);

    // warmup
    matmul<T>(A.data(), B.data(), C.data(), n);

    double t_min = std::numeric_limits<double>::max(), t_sum = 0.0;
    for (int i = 0; i < trials; ++i) {
        double t0 = now_s();
        matmul<T>(A.data(), B.data(), C.data(), n);
        double dt = now_s() - t0;
        if (dt < t_min) t_min = dt;
        t_sum += dt;
    }
    return {t_min, t_sum / trials};
}

int main() {
    // mirror Julia: single-threaded BLAS (Accelerate reads VECLIB_MAXIMUM_THREADS)
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);

    const int sizes[]  = {128, 256, 512, 1024, 2048};
    const int trials   = 500;

    printf("%-6s  %-8s  %-12s  %-12s  %-12s  %-12s  %-8s\n",
           "n", "type", "min(s)", "avg(s)", "min GFLOP/s", "avg GFLOP/s", "speedup");
    printf("%s\n", std::string(78, '-').c_str());

    for (int n : sizes) {
        auto [min32, avg32] = benchmark<float>(n, trials);
        auto [min64, avg64] = benchmark<double>(n, trials);

        printf("%-6d  %-8s  %-12.4f  %-12.4f  %-12.2f  %-12.2f\n",
               n, "float", min32, avg32, gflops(n, min32), gflops(n, avg32));
        printf("%-6d  %-8s  %-12.4f  %-12.4f  %-12.2f  %-12.2f  %.2fx\n\n",
               n, "double", min64, avg64, gflops(n, min64), gflops(n, avg64),
               min64 / min32);
    }
}
