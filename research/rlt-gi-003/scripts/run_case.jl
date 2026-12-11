# RLT-GI-003 — run one Bures–Wasserstein case through the package exactly as
# RLT-GI-002 C5 did, and record the bit-exact (μ̂, Σ̂) trajectory.
#
# Usage: julia --project=. run_case.jl CASE OUTFILE [PERTURB]
#   CASE    : cond4_dt05 | cond4_dt005 | cond16 | scalar_x101
#   PERTURB : none (default) | ulp1 | dtulp | f32 | blas1 | blas2 | seedK
# Output TSV: step, μ₁, μ₂, Σ₁₁, Σ₁₂, Σ₂₂ as Float64 hex (bit exact), then
# terminal metrics exactly as RLT-GI-002 computed them.

include(joinpath(@__DIR__, "..", "..", "rlt-gi-002", "scripts", "common.jl"))
using LinearAlgebra

const CASES = Dict(
    "cond4_dt05"  => (P=Matrix(Diagonal([1e2, 1e-2])), m=[1.0, -1.0], N=50, steps=20000, dt=0.05),
    "cond4_dt005" => (P=Matrix(Diagonal([1e2, 1e-2])), m=[1.0, -1.0], N=50, steps=200000, dt=0.005),
    "cond16"      => (P=Matrix(Diagonal([1e8, 1e-8])), m=[1.0, -1.0], N=50, steps=4000, dt=0.05),
    "cond8"       => (P=Matrix(Diagonal([1e4, 1e-4])), m=[1.0, -1.0], N=50, steps=20000, dt=0.05),
)

function run_case(case, perturb; record=true, seed=7)
    c = CASES[case]
    T = perturb == "f32" ? Float32 : Float64
    if startswith(perturb, "seed")
        seed = parse(Int, perturb[5:end])
    end
    perturb == "blas1" && BLAS.set_num_threads(1)
    perturb == "blas2" && BLAS.set_num_threads(2)
    X = randn(MersenneTwister(seed), 2, c.N)          # identical to RLT-GI-002 bw_run
    if perturb == "ulp1"
        X[1, 1] = nextfloat(X[1, 1])
    end
    dt = perturb == "dtulp" ? nextfloat(c.dt) : c.dt
    t = GaussTarget(c.m, c.P)
    X = T.(X)
    state = GI.ParticleState(X, fill(-log(T(c.N)), c.N), 0)
    s = GeometricSampler(GradientFlow(Wasserstein() ↓ FullRankGaussian()); dt=dt, n_particles=c.N)
    model = AbstractMCMC.LogDensityModel(t)
    rows = Vector{NTuple{5,Float64}}()
    w = fill(1 / c.N, c.N)
    for i in 1:c.steps
        _, state = AbstractMCMC.step(MersenneTwister(i), model, s, state)
        if record
            Y = Float64.(state.particles)
            μ = Y * w
            Yc = Y .- μ
            Σ = (Yc .* w') * Yc'
            push!(rows, (μ[1], μ[2], Σ[1, 1], Σ[1, 2], Σ[2, 2]))
        end
    end
    # terminal metrics, computed as in RLT-GI-002 gi002c bw_run (Float64)
    Y = Float64.(state.particles)
    μ = Y * w
    Yc = Y .- μ
    Σ = (Yc .* w') * Yc'
    me = maximum(abs.((μ .- c.m) .* sqrt.(diag(c.P))))
    ce = opnorm(Σ * c.P - I)
    rk = rank(Σ; rtol=1e-10)
    return rows, (me, ce, rk, all(isfinite, Y))
end

if abspath(PROGRAM_FILE) == @__FILE__
    case = ARGS[1]; out = ARGS[2]; perturb = length(ARGS) >= 3 ? ARGS[3] : "none"
    rows, (me, ce, rk, fin) = run_case(case, perturb)
    open(out, "w") do io
        println(io, "# case=$case perturb=$perturb cpu=$(Sys.CPU_NAME) blas=$(BLAS.get_config()) threads=$(BLAS.get_num_threads()) coretype=$(get(ENV, "OPENBLAS_CORETYPE", "auto")) julia=$(VERSION)")
        println(io, "# terminal\tmean_err=$(me)\tcov_err=$(ce)\trank=$(rk)\tfinite=$(fin)")
        for (i, r) in enumerate(rows)
            println(io, i, '\t', join((string(reinterpret(UInt64, x); base=16, pad=16) for x in r), '\t'))
        end
    end
    println("$case $perturb mean_err=$me cov_err=$ce rank=$rk")
end
