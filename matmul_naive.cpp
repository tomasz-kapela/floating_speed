#include <benchmark/benchmark.h>
#include <cstdlib>
#include <vector>

template <typename T>
static void fill_random(std::vector<T>& v) {
    for (auto& x : v)
        x = static_cast<T>(rand()) / RAND_MAX;
}

template <typename T>
static void matmul(const std::vector<T>& A,
                   const std::vector<T>& B,
                         std::vector<T>& C, int n) {
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            T a = A[i * n + k];
            for (int j = 0; j < n; ++j)
                C[i * n + j] += a * B[k * n + j];
        }
}

template <typename T>
static void BM_Matmul(benchmark::State& state) {
    int n = state.range(0);
    size_t sz = (size_t)n * n;
    std::vector<T> A(sz), B(sz), C(sz);
    fill_random(A);
    fill_random(B);

    for (auto _ : state) {
        std::fill(C.begin(), C.end(), T{0});
        matmul<T>(A, B, C, n);
        benchmark::DoNotOptimize(C.data());
        benchmark::ClobberMemory();
    }

    state.SetItemsProcessed(state.iterations());
    // report GFLOP/s as a custom counter
    state.counters["GFLOP/s"] = benchmark::Counter(
        2.0 * n * n * n,
        benchmark::Counter::kIsIterationInvariantRate,
        benchmark::Counter::kIs1000
    );
}

static const std::vector<int> kSizes = {64, 128, 255, 256, 257, 512};

BENCHMARK(BM_Matmul<float>)->Name("float")->Apply([](::benchmark::Benchmark* b){
    for (int n : kSizes) b->Arg(n);
});
BENCHMARK(BM_Matmul<double>)->Name("double")->Apply([](::benchmark::Benchmark* b){
    for (int n : kSizes) b->Arg(n);
});

BENCHMARK_MAIN();
