using LinearAlgebra
using Printf

BLAS.set_num_threads(1)

function benchmark_matmul(::Type{T}, n::Int, trials::Int) where T
    A = rand(T, n, n)
    B = rand(T, n, n)
    # warmup
    C = A * B
    times = Vector{Float64}(undef, trials)
    for i in 1:trials
        t = time_ns()
        C = A * B
        times[i] = (time_ns() - t) / 1e9
    end
    return minimum(times), sum(times) / trials
end

function gflops(n::Int, elapsed::Float64)
    # matrix multiply is 2n^3 flops
    return 2n^3 / elapsed / 1e9
end

sizes = [128, 256, 512, 1024, 2048]
trials = 500

@printf("%-6s  %-8s  %-12s  %-12s  %-12s  %-12s  %-8s\n",
        "n", "type", "min(s)", "avg(s)", "min GFLOP/s", "avg GFLOP/s", "speedup")
println(repeat("-", 78))

for n in sizes
    t_min32, t_avg32 = benchmark_matmul(Float32, n, trials)
    t_min64, t_avg64 = benchmark_matmul(Float64, n, trials)

    @printf("%-6d  %-8s  %-12.4f  %-12.4f  %-12.2f  %-12.2f\n",
            n, "Float32", t_min32, t_avg32,
            gflops(n, t_min32), gflops(n, t_avg32))
    @printf("%-6d  %-8s  %-12.4f  %-12.4f  %-12.2f  %-12.2f  %.2fx\n",
            n, "Float64", t_min64, t_avg64,
            gflops(n, t_min64), gflops(n, t_avg64),
            t_min64 / t_min32)
    println()
end
