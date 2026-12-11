# RLT-GI-003 — dynamics of the executed clipped Bures–Wasserstein map.
#
# B1 Reduced model (reference/BWReference.jl) vs package, Float64.
# B2 Sensitivity: reduced model in BigFloat at 256/512/1024 bits from the
#    package's exact initial (μ̂₀, Σ̂₀); divergence steps give the finite-time
#    Lyapunov exponent and the precision a terminal value would require.
# B3 Local stability: Jacobian of the reduced map at (m, P⁻¹), by BigFloat
#    central differences, vs the analytical multipliers
#        mean modes       1 − dt·pᵢ
#        covariance modes 1 − dt·(pᵢ + pⱼ)
# B4 Global behaviour: scalar covariance map basin scan; random SPD starts in
#    2-D; the cond-1e16 divergence with and without the ε_Σ floor.

include(joinpath(@__DIR__, "..", "..", "rlt-gi-002", "scripts", "common.jl"))
include(joinpath(@__DIR__, "..", "reference", "BWReference.jl"))
using .BWReference
using LinearAlgebra
using Test

const OUT = get(ENV, "GI003_OUT", joinpath(@__DIR__, "..", "results"))
mkpath(OUT)

empirical(X::AbstractMatrix{T}) where {T} = (N = size(X, 2); μ = vec(sum(X; dims=2)) / N;
    Xc = X .- μ; (μ, (Xc * Xc') / N))

function package_traj(P, m, N, steps, dt; seed=7)
    X = randn(MersenneTwister(seed), 2, N)
    X0 = copy(X)
    st = GI.ParticleState(X, fill(-log(Float64(N)), N), 0)
    s = GeometricSampler(GradientFlow(Wasserstein() ↓ FullRankGaussian()); dt=dt, n_particles=N)
    model = AbstractMCMC.LogDensityModel(GaussTarget(m, P))
    tr = Tuple{Vector{Float64},Matrix{Float64}}[]
    for i in 1:steps
        _, st = AbstractMCMC.step(MersenneTwister(i), model, s, st)
        push!(tr, empirical(st.particles))
    end
    return X0, tr
end

stiffdev(a, b, P) = abs(a[1] - b[1]) * sqrt(P[1, 1])

# ---------------------------------------------------------------------------
# B1 reduced model vs package (Float64)
# ---------------------------------------------------------------------------
b1 = Any[]
for (lab, P, dt, steps) in (("cond4 dt·λmax=0.5", Matrix(Diagonal([1e2, 1e-2])), 0.005, 3000),
                            ("cond4 dt·λmax=5", Matrix(Diagonal([1e2, 1e-2])), 0.05, 3000),
                            ("cond16 dt·λmax=5e6", Matrix(Diagonal([1e8, 1e-8])), 0.05, 3000))
    m = [1.0, -1.0]
    X0, tr = package_traj(P, m, 50, steps, dt)
    μ0, Σ0 = empirical(X0)
    p = BWParams(m, P, dt)
    s = BWState(μ0, Σ0)
    maxrel = 0.0; first_dev = 0; dev_at_end = 0.0
    for i in 1:steps
        s = bw_step(s, p)
        rel = max(maximum(abs.(s.μ .- tr[i][1])) / max(1, maximum(abs.(tr[i][1]))),
                  maximum(abs.(s.Σ .- tr[i][2])) / max(eps(), maximum(abs.(tr[i][2]))))
        i <= 50 && (maxrel = max(maxrel, rel))
        first_dev == 0 && stiffdev(s.μ, tr[i][1], P) > 0.1 && (first_dev = i)
    end
    push!(b1, (lab, fmt(maxrel), first_dev == 0 ? "none ≤ $steps" : string(first_dev)))
    @printf("B1 %-22s max rel diff first 50 steps %.2e; stiff-mean deviation >0.1σ first at %s\n", lab, maxrel, b1[end][3])
end
write_tsv(joinpath(OUT, "B1_reduced_vs_package.tsv"), ("case", "max_rel_diff_first50", "first_step_stiff_mean_dev_gt_0.1sd"), b1)

# ---------------------------------------------------------------------------
# B2 sensitivity in the chaotic regime (cond 1e4, dt·λmax = 5)
# ---------------------------------------------------------------------------
P4 = Matrix(Diagonal([1e2, 1e-2])); m = [1.0, -1.0]; dt4 = 0.05
X0, trpk = package_traj(P4, m, 50, 3000, dt4)
function big_traj(bits, n)
    setprecision(BigFloat, bits) do
        Xb = BigFloat.(X0)                         # exact: Float64 ⊂ BigFloat
        μ, Σ = empirical(Xb)
        p = BWParams(BigFloat.(m), BigFloat.(P4), BigFloat(dt4))
        s = BWState(μ, Σ)
        out = Vector{Vector{Float64}}(undef, n)
        for i in 1:n
            s = bw_step(s, p)
            out[i] = Float64.([s.μ; vec(s.Σ)])
        end
        out
    end
end
nB = 3000
tb = Dict(b => big_traj(b, nB) for b in (256, 512, 1024))
firstdev(a, b) = something(findfirst(i -> abs(a[i][1] - b[i][1]) * 10 > 0.1, 1:nB), nB + 1)
d256_512 = firstdev(tb[256], tb[512])
d512_1024 = firstdev(tb[512], tb[1024])
f64_1024 = something(findfirst(i -> abs(trpk[i][1][1] - tb[1024][i][1]) * 10 > 0.1, 1:nB), nB + 1)
λL = 256 * log(2) / (d512_1024 - d256_512)                 # nats per step
@printf("B2 divergence (>0.1σ): 256 vs 512 bits at step %d; 512 vs 1024 at %d; package Float64 vs 1024 at %d\n", d256_512, d512_1024, f64_1024)
@printf("B2 finite-time Lyapunov exponent ≈ %.4f per step; bits needed for step 20000 ≈ %.0f\n", λL, 20000 * λL / log(2))
# Ensemble statistic that IS reproducible: invariant bound of |e| (see B5)
write_tsv(joinpath(OUT, "B2_sensitivity.tsv"), ("quantity", "value"),
    [("first_dev_256_vs_512_bits", d256_512), ("first_dev_512_vs_1024_bits", d512_1024),
     ("first_dev_package_f64_vs_1024_bits", f64_1024), ("lyapunov_per_step", @sprintf("%.6f", λL)),
     ("bits_for_terminal_step_20000", @sprintf("%.0f", 20000 * λL / log(2))),
     ("predicted_f64_horizon_steps", @sprintf("%.0f", 53 * log(2) / λL))])

# ---------------------------------------------------------------------------
# B3 local stability: Jacobian at the fixed point
# ---------------------------------------------------------------------------
function jacobian_at_fixed(P, m, dt; bits=256)
    setprecision(BigFloat, bits) do
        T = BigFloat
        p = BWParams(T.(m), T.(P), T(dt))
        Σs = inv(T.(P))
        pack(s) = [s.μ[1], s.μ[2], s.Σ[1, 1], s.Σ[1, 2], s.Σ[2, 2]]
        unpack(v) = BWState([v[1], v[2]], [v[3] v[4]; v[4] v[5]])
        z = [T(m[1]), T(m[2]), Σs[1, 1], Σs[1, 2], Σs[2, 2]]
        h = T(10)^-40
        J = zeros(T, 5, 5)
        for k in 1:5
            e = zeros(T, 5); e[k] = h
            J[:, k] = (pack(bw_step(unpack(z + e), p)) - pack(bw_step(unpack(z - e), p))) / (2h)
        end
        Float64.(J)
    end
end
b3 = Any[]
let maxerr = 0.0
    for (P, dt) in ((Matrix(Diagonal([2.0, 0.5])), 0.3), (Matrix(Diagonal([2.0, 0.5])), 0.6),
                    ([2.0 0.7; 0.7 1.0], 0.2), ([2.0 0.7; 0.7 1.0], 0.45), ([1e2 0; 0 1e-2], 0.005),
                    ([1e2 0; 0 1e-2], 0.05), ([3.0 -1.0; -1.0 2.0], 0.31))
        J = jacobian_at_fixed(P, [0.3, -0.2], dt)
        λJ = sort(real.(eigvals(J)))
        pe = eigvals(Symmetric(P))
        pred = sort([1 - dt * pe[1], 1 - dt * pe[2], 1 - 2dt * pe[1], 1 - dt * (pe[1] + pe[2]), 1 - 2dt * pe[2]])
        err = maximum(abs.(λJ .- pred))
        maxerr = max(maxerr, err)
        ρ = maximum(abs.(pred))
        push!(b3, (string(P), dt, @sprintf("%.4f", dt * maximum(pe)), join(@sprintf("%.6f", x) for x in λJ), join(@sprintf("%.6f", x) for x in pred), fmt(err), ρ < 1 ? "locally stable" : "locally unstable"))
        @printf("B3 P=%-28s dt=%-6g dt·λmax=%-7.4f ρ=%.4f |eig(J) − predicted|=%.1e  %s\n", string(P), dt, dt * maximum(pe), ρ, err, b3[end][end])
    end
    @testset "B3 analytical multipliers" begin
        @test maxerr < 1e-12
    end
end
write_tsv(joinpath(OUT, "B3_local_multipliers.tsv"), ("P", "dt", "dt_lambda_max", "eig_J_numeric", "eig_predicted", "max_abs_diff", "verdict"), b3)

# ---------------------------------------------------------------------------
# B4 global behaviour
# ---------------------------------------------------------------------------
# Scalar covariance map in u = σ²p, x = dt·p (floor inactive for u·(1/p) ≥ 1e-6):
#   u' = u·exp(2·clamp(x(1/u − 1), −½, ½))
g(u, x) = u * exp(2 * clamp(x * (1 / u - 1), -0.5, 0.5))
# horizon scaled to the slowest local rate: n ≈ 30/(1 − |g'(1)|) near x = 1
horizon(x) = min(2_000_000, 4000 + ceil(Int, 30 / max(1 - abs(1 - 2x), 1e-6)))
function classify(u0, x; n=horizon(x))
    u = u0
    for _ in 1:n
        u = g(u, x)
    end
    a = u; b = g(u, x); c = g(b, x)
    abs(a - 1) < 1e-9 && abs(b - 1) < 1e-9 && return "fixed"
    abs(a - c) < 1e-9 && abs(a - b) > 1e-6 && return "2-cycle"
    return "other"
end
b4 = Any[]
for x in (0.1, 0.5, 0.9, 0.99, 0.999, 1.001, 1.01, 1.1, 1.5, 2.0, 3.0, 10.0)
    cls = Dict{String,Int}()
    for u0 in exp10.(range(-6, 6; length=241))
        c = classify(u0, x); cls[c] = get(cls, c, 0) + 1
    end
    u = 0.7; for _ in 1:horizon(x); u = g(u, x); end
    cyc = (u, g(u, x))
    push!(b4, (x, get(cls, "fixed", 0), get(cls, "2-cycle", 0), get(cls, "other", 0), @sprintf("%.6f/%.6f", minimum(cyc), maximum(cyc))))
    @printf("B4 scalar x=%-6g fixed %3d  2-cycle %3d  other %d  (late values %s)\n", x, b4[end][2:end]...)
end
write_tsv(joinpath(OUT, "B4_scalar_basin_scan.tsv"), ("x_dt_p", "starts_to_fixed", "starts_to_2cycle", "other", "late_values"), b4)

# Flip bifurcation at x = 1: g'(1) = 1 − 2x; near x = 1⁺ the 2-cycle amplitude
# grows like √(x − 1) while the clip is inactive.
flip = Any[]
for x in (1.0001, 1.001, 1.01, 1.04)
    u = 0.9; for _ in 1:200000; u = g(u, x); end
    a = abs(u - 1)
    push!(flip, (x, fmt(a), fmt(a / sqrt(x - 1))))
end
write_tsv(joinpath(OUT, "B4_flip_bifurcation.tsv"), ("x", "cycle_amplitude", "amplitude_over_sqrt_x_minus_1"), flip)
foreach(r -> @printf("B4 flip x=%-7g amplitude %s  ratio %s\n", r...), flip)

# 2-D: random SPD initial covariances and means (reference model). Horizon
# scaled to the slowest local multiplier ρ_min = min over modes of (1 − |mult|):
# n = 30/ρ_min, so convergence to 1e-6 is resolvable; outcomes: converged,
# not converged (states listed by their late behaviour).
b4b = Any[]
let rng = MersenneTwister(99)
    for (P, dt, nstarts) in (([2.0 0.7; 0.7 1.0], 0.4, 200), (Matrix(Diagonal([1e2, 1e-2])), 0.0099, 20),
                             ([2.0 0.7; 0.7 1.0], 0.5, 200), (Matrix(Diagonal([1e2, 1e-2])), 0.0101, 20))
        pe = eigvals(Symmetric(P))
        mult = [1 - dt * pe[1], 1 - dt * pe[2], 1 - 2dt * pe[1], 1 - dt * sum(pe), 1 - 2dt * pe[2]]
        gap = minimum(1 .- abs.(mult))
        n = gap > 0 ? min(400_000, ceil(Int, 30 / gap)) : 20_000
        p = BWParams([0.3, -0.2], P, dt)
        conv = 0
        for _ in 1:nstarts
            L = randn(rng, 2, 2) .* exp10.(rand(rng, 2, 2) .* 4 .- 2)
            Σ0 = L * L' + 1e-4I
            μ0 = [0.3, -0.2] .+ randn(rng, 2) .* 10
            s = bw_run(BWState(μ0, Σ0), p, n)
            me, ce = metrics(s, p)
            conv += (me < 1e-6 && ce < 1e-6)
        end
        push!(b4b, (string(P), dt, @sprintf("%.4f", dt * maximum(pe)), @sprintf("%.6f", maximum(abs.(mult))), n, conv, nstarts))
        @printf("B4 2-D P=%-26s dt·λmax=%.4f ρ=%.6f n=%d converged %d/%d random starts\n", string(P), dt * maximum(pe), maximum(abs.(mult)), n, conv, nstarts)
    end
end
write_tsv(joinpath(OUT, "B4_2d_random_starts.tsv"), ("P", "dt", "dt_lambda_max", "spectral_radius", "steps", "converged", "total"), b4b)

# cond 1e16: role of the ε_Σ floor and of the step size (reference model, Float64)
b4c = Any[]
let P = Matrix(Diagonal([1e8, 1e-8])), m = [1.0, -1.0]
    X0c = randn(MersenneTwister(7), 2, 50)
    μ0, Σ0 = empirical(X0c)
    for (lab, dt, epsΣ) in (("dt=0.05, floor 1e-6 (package)", 0.05, 1e-6), ("dt=0.05, floor 0", 0.05, 0.0),
                            ("dt=5e-9 (dt·λmax=0.5), floor 1e-6", 5e-9, 1e-6), ("dt=5e-9, floor 0", 5e-9, 0.0))
        p = BWParams{Float64}(m, P, dt, 0.5, 2.0, epsΣ)
        s = BWState(μ0, Σ0)
        n = 4000; ok = true
        for i in 1:n
            s = bw_step(s, p)
            ok = all(isfinite, s.Σ) && all(isfinite, s.μ)
            ok || break
        end
        me, ce = ok ? metrics(s, p) : (NaN, NaN)
        λΣ = ok ? sort(abs.(jacobi_eigen(s.Σ)[1])) : [NaN, NaN]
        push!(b4c, (lab, fmt(me), fmt(ce), fmt(λΣ[1] / λΣ[2])))
        @printf("B4 cond16 %-36s mean err %.3e  cov err %.3e  eig ratio %.2e\n", lab, me, ce, λΣ[1] / λΣ[2])
    end
end
write_tsv(joinpath(OUT, "B4_cond16_mechanism.tsv"), ("configuration", "mean_err", "cov_err", "eig_ratio_min_over_max"), b4c)
