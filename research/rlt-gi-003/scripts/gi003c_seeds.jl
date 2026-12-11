# RLT-GI-003C — initial-condition ensemble, cond 1e4, dt·λmax = 5 (package, Float64).
# For seeds 1–20: late stiff-variance cycle values (u = σ²p over the last 4 steps),
# terminal mean error, and the invariant envelope 2·max_k √(u_k + ε p) over steps
# 2001–3000. Shows: the clipped 2-cycle is a neutral family (values depend on the
# start; ratio e), and every terminal mean error lies inside its own envelope.
include(joinpath(@__DIR__, "..", "..", "rlt-gi-002", "scripts", "common.jl"))
using LinearAlgebra
const OUT = get(ENV, "GI003_OUT", joinpath(@__DIR__, "..", "results"))
P = Matrix(Diagonal([1e2, 1e-2])); m = [1.0, -1.0]; dt = 0.05; N = 50; n = 3000
rows = Any[]
for seed in 1:20
    X = randn(MersenneTwister(seed), 2, N)
    st = GI.ParticleState(X, fill(-log(Float64(N)), N), 0)
    s = GeometricSampler(GradientFlow(Wasserstein() ↓ FullRankGaussian()); dt=dt, n_particles=N)
    model = AbstractMCMC.LogDensityModel(GaussTarget(m, P))
    env = 0.0; u = Float64[]; me = 0.0
    for k in 1:n
        _, st = AbstractMCMC.step(MersenneTwister(k), model, s, st)
        μ = vec(sum(st.particles; dims=2)) / N; Xc = st.particles .- μ; Σ = (Xc * Xc') / N
        uk = Σ[1, 1] * P[1, 1]
        k > 2000 && k < n && (env = max(env, 2sqrt(uk + 1e-6 * P[1, 1])))
        k > n - 4 && push!(u, uk)
        me = abs(μ[1] - m[1]) * sqrt(P[1, 1])
    end
    push!(rows, (seed, join((@sprintf("%.6f", x) for x in u), ","), @sprintf("%.6f", maximum(u) / minimum(u)), fmt(me), fmt(env), me <= env))
    println(join(rows[end], "  "))
end
write_tsv(joinpath(OUT, "C1_seed_ensemble.tsv"), ("seed", "stiff_u_last4", "cycle_ratio", "terminal_stiff_mean_err", "envelope_2001_2999", "inside"), rows)
