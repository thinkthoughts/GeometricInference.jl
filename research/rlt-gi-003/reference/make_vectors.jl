# RLT-GI-003 — generate VIS-002 test vectors from the Julia reference model.
# Writes reference/vis002_vectors.json. Each case carries its initial state,
# parameters, the Float64 Julia trajectory, and the check that applies:
#   "pointwise"  — stable regime: match every step (rtol 1e-10)
#   "horizon"    — chaotic regime: match the first 20 steps (rtol 1e-6), then
#                  only the invariant envelope (bound) and the covariance
include(joinpath(@__DIR__, "BWReference.jl"))
using .BWReference, Random, LinearAlgebra, Printf

function init(P, m, N, seed)
    X = randn(MersenneTwister(seed), length(m), N)
    μ = vec(sum(X; dims=2)) / N; Xc = X .- μ
    return BWState(μ, (Xc * Xc') / N)
end
jarr(v::AbstractVector) = "[" * join((repr(Float64(x)) for x in v), ",") * "]"
jmat(A::AbstractMatrix) = "[" * join((jarr(A[i, :]) for i in 1:size(A, 1)), ",") * "]"

cases = [
    ("scalar_x0.5", fill(1.0, 1, 1), [0.0], 0.5, 50, "pointwise"),
    ("scalar_x0.99", fill(1.0, 1, 1), [0.0], 0.99, 200, "pointwise"),
    ("scalar_x1.01", fill(1.0, 1, 1), [0.0], 1.01, 200, "pointwise"),
    ("scalar_x1.5", fill(1.0, 1, 1), [0.0], 1.5, 200, "pointwise"),
    ("scalar_x3.0", fill(1.0, 1, 1), [0.0], 3.0, 300, "horizon"),
    ("cond4_dt0.005", Matrix(Diagonal([1e2, 1e-2])), [1.0, -1.0], 0.005, 300, "pointwise"),
    ("cond4_dt0.05", Matrix(Diagonal([1e2, 1e-2])), [1.0, -1.0], 0.05, 300, "horizon"),
    ("full_P_dt0.2", [2.0 0.7; 0.7 1.0], [0.3, -0.2], 0.2, 200, "pointwise"),
]
open(joinpath(@__DIR__, "vis002_vectors.json"), "w") do io
    println(io, "{\"source\":\"RLT-GI-003 reference/BWReference.jl\",\"initial_particles\":\"randn(MersenneTwister(7), d, 50)\",\"cases\":[")
    for (ci, (name, P, m, dt, n, check)) in enumerate(cases)
        s0 = init(P, m, 50, 7)
        p = BWParams(m, P, dt)
        tr = bw_run(s0, p, n; record=true)
        me, ce = metrics(tr[end], p)
        println(io, "{\"name\":\"$name\",\"check\":\"$check\",\"P\":$(jmat(P)),\"m\":$(jarr(m)),\"dt\":$dt,\"steps\":$n,")
        println(io, "\"mu0\":$(jarr(s0.μ)),\"Sigma0\":$(jmat(s0.Σ)),")
        println(io, "\"mu\":[", join((jarr(t.μ) for t in tr), ","), "],")
        println(io, "\"Sigma\":[", join((jmat(t.Σ) for t in tr), ","), "],")
        println(io, "\"terminal\":{\"meanErr\":$(repr(me)),\"covErr\":$(repr(ce))}}", ci < length(cases) ? "," : "")
    end
    println(io, "]}")
end
println("wrote vis002_vectors.json")
