# RLT-GI-003 — pre-registered sensitivity classification of the RLT-GI-002
# Bures–Wasserstein result cells (see CRITERIA.md).
#
# Inputs: only the RLT-GI-002 experiment definitions (P, m, N, steps, dt, seed)
# and the reduced reference model. No result file from any environment is read.
# For each configuration it computes, with the reference model:
#   * the exact initial (μ̂₀, Σ̂₀) from the deterministic initial particles;
#   * a precision ladder (256 vs 512 bits) → finite-time Lyapunov exponents
#     λ_μ (mean subsystem) and λ_Σ (covariance subsystem, which is autonomous);
#   * divergence: growth of the metrics over the run, in 256-bit arithmetic;
#   * the stiff-coordinate covariance envelope used by the invariant bound.
# Output: criteria/classification.tsv (one row per configuration and metric).

include(joinpath(@__DIR__, "..", "reference", "BWReference.jl"))
using .BWReference
using LinearAlgebra, Random, Printf

const U = eps(Float64) / 2          # unit roundoff
const C_ROUND = 64                  # per-step relative rounding constant (see CRITERIA.md §3)
const RTOL = 1e-6                   # determined-cell tolerance (RLT-GI-002 value, retained)
const KMAX = 1500                   # ladder window

struct Config
    file::String; row::String; P::Matrix{Float64}; m::Vector{Float64}
    N::Int; steps::Int; dt::Float64; seed::Int
end

function initial_state(c::Config, ::Type{T}) where {T}
    X = T.(randn(MersenneTwister(c.seed), length(c.m), c.N))   # exactly the package's initial particles
    μ = vec(sum(X; dims=2)) / c.N
    Xc = X .- μ
    return BWState(μ, (Xc * Xc') / c.N)
end

stiff(c) = argmax(diag(c.P))
mean_dev(a, b, c) = maximum(abs.(a.μ .- b.μ) .* sqrt.(diag(c.P)))
cov_dev(a, b, c) = maximum(abs.((a.Σ .- b.Σ) * c.P))

function ladder(c::Config)
    K = min(c.steps, KMAX)
    run(bits) = setprecision(BigFloat, bits) do
        T = BigFloat
        p = BWParams(T.(c.m), T.(c.P), T(c.dt))
        s = initial_state(c, T)
        tr = Vector{BWState{BigFloat}}(undef, K)
        for k in 1:K
            s = bw_step(s, p)
            tr[k] = s
        end
        tr
    end
    a = run(256); b = run(512)
    # differences evaluated at 512 bits, so the 2^-256 separation is visible
    dμ, dΣ = setprecision(BigFloat, 512) do
        Pb = BigFloat.(c.P); sd = sqrt.(BigFloat.(diag(c.P)))
        ([Float64(maximum(abs.((a[k].μ .- b[k].μ) .* sd))) for k in 1:K],
         [Float64(maximum(abs.((a[k].Σ .- b[k].Σ) * Pb))) for k in 1:K])
    end
    a64 = [BWState(Float64.(x.μ), Float64.(x.Σ)) for x in a]
    return a64, dμ, dΣ
end

# Finite-time exponent from the ladder separation d_k. Saturation (d ≥ 1e-3)
# gives λ directly. Otherwise λ is the log-slope over the second half of the
# window, counted as positive only if d grows by ≥ 1e3 across that half
# (smaller changes are indistinguishable from rounding noise at the floor).
function lyap(d)
    K = length(d)
    d0 = 2.0^-256
    ks = findfirst(>=(1e-3), d)
    ks !== nothing && return log(1e-3 / d0) / ks, true
    lo = K ÷ 2
    if d[K] < 1e3 * max(d[lo], 1e-300)
        return min(0.0, log(max(d[K], 1e-300) / max(d[lo], 1e-300)) / (K - lo)), false
    end
    y = log.(max.(d[lo:K], 1e-300)); x = collect(lo:K)
    slope = sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
    return slope, false
end
mean(v) = sum(v) / length(v)

function metrics64(s, c)
    me = maximum(abs.((s.μ .- c.m) .* sqrt.(diag(c.P))))
    ce = opnorm(s.Σ * c.P - I)
    return me, ce
end

# Package-level 1-ULP ensemble (used only outside the reference domain):
# relative spread of the terminal metric over 8 runs, each with one initial
# particle coordinate moved by one ULP. Environment-independent: one host,
# one BLAS kernel; only the input is perturbed.
include(joinpath(@__DIR__, "..", "..", "rlt-gi-002", "scripts", "common.jl"))
function ensemble_spread(c::Config, metric)
    vals = Float64[]
    for k in 0:8
        X = randn(MersenneTwister(c.seed), length(c.m), c.N)
        k > 0 && (X[mod1(k, length(X))] = nextfloat(X[mod1(k, length(X))]))
        st, _ = run_flow(Wasserstein() ↓ FullRankGaussian(), GaussTarget(c.m, c.P), X, c.dt * c.steps, c.steps)
        w = fill(1 / c.N, c.N); μ = st.particles * w; Xc = st.particles .- μ; Σ = (Xc .* w') * Xc'
        push!(vals, metric == "mean_err" ? maximum(abs.((μ .- c.m) .* sqrt.(diag(c.P)))) : opnorm(Σ * c.P - I))
    end
    return (maximum(vals) - minimum(vals)) / max(abs(vals[1]), 1e-300)
end

configs = Config[]
P4 = Matrix(Diagonal([1e2, 1e-2])); m2 = [1.0, -1.0]
push!(configs, Config("C5_bw_conditioning.tsv", "well-conditioned d=2", [2.0 0.5; 0.5 1.0], m2, 50, 400, 0.05, 7))
push!(configs, Config("C5_bw_conditioning.tsv", "cond 1e4 d=2, dt·λmax=5", P4, m2, 50, 20000, 0.05, 7))
push!(configs, Config("C5_bw_conditioning.tsv", "cond 1e4 d=2, dt·λmax=0.5", P4, m2, 50, 200000, 0.005, 7))
push!(configs, Config("C5_bw_conditioning.tsv", "cond 1e8 d=2, dt·λmax=500", Matrix(Diagonal([1e4, 1e-4])), m2, 50, 20000, 0.05, 7))
push!(configs, Config("C5_bw_conditioning.tsv", "cond 1e16 d=2, dt·λmax=5e6", Matrix(Diagonal([1e8, 1e-8])), m2, 50, 4000, 0.05, 7))
push!(configs, Config("C5_bw_conditioning.tsv", "d=5, N=4 (N ≤ d)", Matrix(1.0I, 5, 5), zeros(5), 4, 400, 0.05, 7))
push!(configs, Config("C5_bw_conditioning.tsv", "d=5, N=6 (N = d+1)", Matrix(1.0I, 5, 5), zeros(5), 6, 400, 0.05, 7))
for x in (0.5, 0.9, 0.99, 1.01, 1.1, 1.5, 1.9, 2.1, 3.0)
    push!(configs, Config("C5_bw_stability_threshold.tsv", string(x), fill(1.0, 1, 1), [0.0], 50, 3000, x, 7))
end
push!(configs, Config("C5_stiff_mean_trajectory.tsv", "all", Matrix(Diagonal([1e4, 1.0])), [1.0, 0.0], 40, 200, 0.05, 11))

rows = Any[]
for c in configs
    t0 = time()
    a, dμ, dΣ = ladder(c)
    λμ, satμ = lyap(dμ)
    λΣ, satΣ = lyap(dΣ)
    # Float64 reference over the full run: initial and terminal metrics, divergence,
    # and per-coordinate invariant bounds (CRITERIA.md §4):
    #   |e_{i,n}| ≤ max(|e_{i,j}|, 2·max_{j≤k<n} √(Σ_reg,k,ii)) in target-std units.
    p = BWParams(c.m, c.P, c.dt)
    s = initial_state(c, Float64)
    me0, ce0 = metrics64(s, c)
    d = length(c.m); sdv = sqrt.(diag(c.P)); εp = 1e-6 .* diag(c.P)
    E = zeros(c.steps + 1, d); Uv = zeros(c.steps + 1, d)   # e_k (std units), u_k + ε p (std² units)
    E[1, :] = abs.(s.μ .- c.m) .* sdv; Uv[1, :] = diag(s.Σ) .* diag(c.P) .+ εp
    finite = true; nrun = c.steps
    # Reference-model domain: Σ̂ nonsingular (N ≥ d+1). Otherwise rounding noise in
    # the null space is multiplied by the ε_Σ floor and the reduced model is not a
    # faithful reference; sensitivity is then measured on the package itself.
    in_domain = c.N >= d + 1
    for k in 1:c.steps
        s = bw_step(s, p)
        finite = all(isfinite, s.Σ) && all(isfinite, s.μ)
        if !finite
            nrun = k - 1; break
        end
        E[k + 1, :] = abs.(s.μ .- c.m) .* sdv; Uv[k + 1, :] = diag(s.Σ) .* diag(c.P) .+ εp
        if minimum(diag(s.Σ)) < 0
            in_domain = false
        end
    end
    meT, ceT = finite ? metrics64(s, c) : (Inf, Inf)
    me256, ce256 = metrics64(a[end], c)
    divergent = (!finite || ceT >= 1e3 * ce0) && (ce256 >= 1e3 * ce0 || c.steps > KMAX)
    # Envelope M_i(j) = 2·max_{j≤k<n} √(u_k + εp) (suffix maximum); bound from j = 0
    # always holds; a tighter bound uses the first deterministic entry step j with
    # e_{i,j} ≤ M_i(j)·(1 − 1e-3) and predicted sensitivity at j ≤ RTOL/10.
    Bμ = 0.0; jentry = 0
    if !divergent && isdiag(c.P) && in_domain
        for i in 1:d
            M = zeros(nrun + 1); acc = 0.0
            for k in nrun:-1:0
                acc = max(acc, 2sqrt(max(Uv[k + 1, i], 0.0))); M[k + 1] = acc
            end
            B0 = max(E[1, i], M[1])
            Bi = B0; ji = 0
            λμ0 = max(lyap(dμ)[1], 0.0)
            # M is non-increasing in j, so the tightest valid bound comes from the
            # latest entry step that is still deterministic (predicted sensitivity
            # ≤ RTOL/10, so every Float64 environment is inside at that step).
            for j in 0:nrun
                exp(λμ0 * j) * max(j, 1) * C_ROUND * U > RTOL / 10 && break
                if E[j + 1, i] <= M[j + 1] * (1 - 1e-3) && M[j + 1] <= Bi
                    Bi = M[j + 1]; ji = j
                end
            end
            if Bi > Bμ
                Bμ = Bi; jentry = ji
            end
        end
    end
    rank_deficient_identity = string(c.P == Matrix(1.0I, d, d) && c.N <= d)
    for (metric, λ, sat) in (("mean_err", λμ, satμ), ("cov_err", λΣ, satΣ))
        amp = exp(max(λ, 0.0) * c.steps)
        pred = amp * c.steps * C_ROUND * U
        if !in_domain
            spread = ensemble_spread(c, metric)
            λ = NaN; sat = false
            cls = spread <= RTOL / 100 ? "DETERMINED_BY_ENSEMBLE" : "UNDETERMINED"
            push!(rows, (c.file, c.row, metric, cls, "NaN", "false", @sprintf("%.3e", spread),
                         @sprintf("%.9e", me0), @sprintf("%.9e", ce0), "NaN", 0, string(isdiag(c.P)), rank_deficient_identity))
            continue
        end
        cls = divergent ? "DIVERGENT" : (pred <= RTOL / 10 ? "DETERMINED" : (metric == "mean_err" ? "CHAOTIC_BOUNDED" : "UNDETERMINED"))
        push!(rows, (c.file, c.row, metric, cls, @sprintf("%.6f", λ), sat, @sprintf("%.3e", min(pred, 1e300)),
                     @sprintf("%.9e", me0), @sprintf("%.9e", ce0), @sprintf("%.9e", Bμ * (1 + 1e-6)), jentry, string(isdiag(c.P)), rank_deficient_identity))
    end
    @printf("%-32s %-28s λμ=%8.4f λΣ=%8.4f div=%-5s  (%.0fs)\n", c.file, c.row, λμ, λΣ, divergent, time() - t0)
end

open(joinpath(@__DIR__, "classification.tsv"), "w") do io
    println(io, join(("file", "row", "metric", "class", "lyapunov_per_step", "ladder_saturated", "predicted_f64_rel_sensitivity",
                      "initial_mean_err", "initial_cov_err", "mean_err_invariant_bound", "bound_entry_step", "diagonal_P", "rank_deficient_identity_P"), '\t'))
    foreach(r -> println(io, join(r, '\t')), rows)
end
