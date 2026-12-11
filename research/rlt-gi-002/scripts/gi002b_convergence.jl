# RLT-GI-002B — Package-specific convergence assessment.
#
# Deterministic convergence (no randomness enters):
#   D1  Built-in geometries with analytical solutions, through the package's
#       own Strang dispatch: a single particle under Stein(k) is exactly the
#       gradient flow x' = ∇log π(x) (k(x,x) = 1, ∇k(x,x) = 0), and under
#       Newton()*Stein(k) it is x' = −(x − m) for a Gaussian target. On
#       N(m, P⁻¹) these flows are linear with exact solution via exp.
#       All terms commute, so the splitting error is exactly zero and every
#       observed error is substep (forward-Euler) error.
#   D2  Independently specified non-commuting linear test geometries
#       (LinFlow, common.jl) through the same Strang / LieTrotter dispatch,
#       with exact, forward-Euler and second-order (rk2) subflows.
#   D3  Genuine second-order reference: Heun on the full field, computed
#       independently of the package, and run through the package as a
#       single LinFlow(A+B, :rk2).
#
# Stochastic convergence (Langevin noise):
#   S1  ULA: Wasserstein() with ForwardEuler.
#   S2  Stein(k) ⊕ Wasserstein() with Strang, one particle (one noise draw
#       per step, so Brownian paths can be coupled across step sizes).
#   S3  0.5*Wasserstein() ⊕ 0.5*Wasserstein() with Strang (three noise draws
#       per step; weak analysis only).
#   Each scheme's one-step map is first checked against an explicit linear
#   Gaussian recursion (implementation correspondence). Strong (mean-square,
#   pathwise) and weak (moment) errors against the exact Ornstein–Uhlenbeck
#   solution are then computed in closed form from that recursion, and the
#   strong error is confirmed by Monte Carlo through the package with coupled
#   Brownian paths supplied by QueueRNG.

include(joinpath(@__DIR__, "common.jl"))
using Test

const OUT = get(ENV, "GI002_OUT", joinpath(@__DIR__, "..", "results"))
mkpath(OUT)

const LEVELS = 3:12            # n = 2^3 … 2^12 steps on [0, T]
const T = 1.0
k = SqExponentialKernel()

summary = Any[]   # (experiment, scheme, fitted_order, last_pairwise_order, expected)

function convergence_table(name, scheme, errfun; expected)
    ns = [2^L for L in LEVELS]
    hs = T ./ ns
    errs = [errfun(n) for n in ns]
    p = observed_order(hs[end-5:end], errs[end-5:end])
    pw = pairwise_orders(errs)
    rows = [(n, fmt(h), fmt(e), i == 1 ? "" : @sprintf("%.6f", pw[i-1])) for (i, (n, h, e)) in enumerate(zip(ns, hs, errs))]
    write_tsv(joinpath(OUT, "B_$(name).tsv"), ("n_steps", "h", "error", "pairwise_order"), rows)
    push!(summary, (name, scheme, @sprintf("%.6f", p), @sprintf("%.6f", pw[end]), expected))
    @printf("%-34s %-46s fitted %.4f  last %.4f  (expected %s)\n", name, scheme, p, pw[end], expected)
    return p, pw[end], errs
end

# ---------------------------------------------------------------------------
# D1 Built-in deterministic geometries (single particle)
# ---------------------------------------------------------------------------
P = [2.0 0.6; 0.6 1.0]
m = [0.5, -1.0]
tgt = GaussTarget(m, P)
x0 = reshape([2.0, 1.5], 2, 1)
exact_lin(Afield, x0, T) = m .+ exp(T * Afield) * (vec(x0) .- m)

@testset "D1 premise: one-particle Stein is the gradient flow" begin
    st, _ = run_flow(Stein(k), tgt, x0, 1e-3, 1)
    @test vec(st.particles) ≈ vec(x0) .+ 1e-3 .* (-(P * (vec(x0) .- m))) atol = 1e-15
    st, _ = run_flow(Newton() * Stein(k), tgt, x0, 1e-3, 1)
    @test vec(st.particles) ≈ vec(x0) .- 1e-3 .* (vec(x0) .- m) atol = 1e-12
end

d1 = Dict{String,Any}()
Afull = -1.5 * P
d1["strang"] = convergence_table("D1_strang_stein_halfstein", "Strang(dt): Stein(k) ⊕ 0.5*Stein(k) [package]",
    n -> norm(vec(run_flow(Stein(k) ⊕ 0.5 * Stein(k), tgt, x0, T, n)[1].particles) .- exact_lin(Afull, x0, T)); expected="1 (Euler substeps)")
d1["lie"] = convergence_table("D1_lie_stein_halfstein", "LieTrotter(dt): Stein(k) ⊕ 0.5*Stein(k) [package]",
    n -> norm(vec(run_flow(Stein(k) ⊕ 0.5 * Stein(k), tgt, x0, T, n; integrator=LieTrotter(T / n))[1].particles) .- exact_lin(Afull, x0, T)); expected="1")
d1["euler"] = convergence_table("D1_euler_scaled_stein", "ForwardEuler(dt): 1.5*Stein(k) [package]",
    n -> norm(vec(run_flow(1.5 * Stein(k), tgt, x0, T, n)[1].particles) .- exact_lin(Afull, x0, T)); expected="1")
Anewton = -(Matrix(1.0I, 2, 2) + P)
d1["strang_newton"] = convergence_table("D1_strang_newtonstein_stein", "Strang(dt): (Newton()*Stein(k)) ⊕ Stein(k) [package]",
    n -> norm(vec(run_flow((Newton() * Stein(k)) ⊕ Stein(k), tgt, x0, T, n)[1].particles) .- exact_lin(Anewton, x0, T)); expected="1 (Euler substeps)")

# Analytical leading error constant for the commuting scalar case (D1 / Lean):
# one Strang step with Euler substeps on x' = (α+β)λx has amplification
# (1+αz/2)(1+βz)(1+αz/2) = 1 + (α+β)z + (α²/4+αβ)z² + (α²β/4)z³, z = λh,
# whose z² coefficient differs from (α+β)²/2 by −(α²+2β²)/4.
function strang_euler_scalar(α, β, z)
    return (1 + α * z / 2) * (1 + β * z) * (1 + α * z / 2)
end
@testset "D1 scalar amplification polynomial (matches Lean GI002.strangEuler_expand)" begin
    for (α, β, z) in ((1.0, 0.5, 0.01), (2.0, -3.0, 0.1), (0.3, 0.7, -0.2))
        @test strang_euler_scalar(α, β, z) ≈ 1 + (α + β) * z + (α^2 / 4 + α * β) * z^2 + (α^2 * β / 4) * z^3 rtol = 1e-14
    end
end

# ---------------------------------------------------------------------------
# D2 Non-commuting test geometries through the package's splitting dispatch
# ---------------------------------------------------------------------------
A = [0.0 1.0; -1.0 0.0]
B = [-1.0 0.0; 0.5 -3.0]
C = [0.2 -0.4; 0.0 0.1]
@assert norm(A * B - B * A) > 1
y0 = reshape([1.0, 0.5], 2, 1)
ex2 = exp(T * (A + B)) * vec(y0)
ex3 = exp(T * (A + B + C)) * vec(y0)
f2 = Flat(2)
run_lin(geom, n; integrator=nothing) = vec(run_flow(geom, f2, y0, T, n; integrator=integrator)[1].particles)

d2 = Dict{String,Any}()
d2["strang_exact"] = convergence_table("D2_strang_exact", "Strang dispatch, exact subflows", n -> norm(run_lin(LinFlow(A, :exact) ⊕ LinFlow(B, :exact), n) .- ex2); expected="2")
d2["strang_euler"] = convergence_table("D2_strang_euler", "Strang dispatch, Euler subflows", n -> norm(run_lin(LinFlow(A, :euler) ⊕ LinFlow(B, :euler), n) .- ex2); expected="1")
d2["strang_rk2"] = convergence_table("D2_strang_rk2", "Strang dispatch, second-order subflows", n -> norm(run_lin(LinFlow(A, :rk2) ⊕ LinFlow(B, :rk2), n) .- ex2); expected="2")
d2["lie_exact"] = convergence_table("D2_lietrotter_exact", "LieTrotter dispatch, exact subflows", n -> norm(run_lin(LinFlow(A, :exact) ⊕ LinFlow(B, :exact), n; integrator=LieTrotter(T / n)) .- ex2); expected="1")
d2["strang3_exact"] = convergence_table("D2_strang3_exact", "Strang dispatch, 3 terms, exact subflows", n -> norm(run_lin(LinFlow(A, :exact) ⊕ LinFlow(B, :exact) ⊕ LinFlow(C, :exact), n) .- ex3); expected="2")
d2["strang_scaled_exact"] = convergence_table("D2_strang_scaled_exact", "Strang dispatch, A ⊕ 2*B, exact subflows", n -> norm(run_lin(LinFlow(A, :exact) ⊕ 2.0 * LinFlow(B, :exact), n) .- exp(T * (A + 2B)) * vec(y0)); expected="2")

# ---------------------------------------------------------------------------
# D3 Genuine second-order integration of the full field
# ---------------------------------------------------------------------------
function heun_independent(Afield, y, n)
    h = T / n
    y = copy(y)
    for _ in 1:n
        k1 = Afield * y
        k2 = Afield * (y .+ h .* k1)
        y = y .+ (h / 2) .* (k1 .+ k2)
    end
    return y
end
d3 = Dict{String,Any}()
d3["heun_indep"] = convergence_table("D3_heun_independent", "Heun on A+B (independent of package)", n -> norm(heun_independent(A + B, vec(y0), n) .- ex2); expected="2")
d3["heun_pkg"] = convergence_table("D3_heun_via_package", "LinFlow(A+B,:rk2) via package ForwardEuler", n -> norm(run_lin(LinFlow(A + B, :rk2), n) .- ex2); expected="2")
@testset "D3 package-run Heun equals independent Heun" begin
    for n in (8, 64, 512)
        @test run_lin(LinFlow(A + B, :rk2), n) ≈ heun_independent(A + B, vec(y0), n) rtol = 1e-12
    end
end

@testset "D orders" begin
    @test abs(d1["strang"][1] - 1) < 0.05
    @test abs(d1["strang_newton"][1] - 1) < 0.05
    @test abs(d2["strang_exact"][1] - 2) < 0.05
    @test abs(d2["strang_euler"][1] - 1) < 0.05
    @test abs(d2["strang_rk2"][1] - 2) < 0.05
    @test abs(d2["lie_exact"][1] - 1) < 0.05
    @test abs(d2["strang3_exact"][1] - 2) < 0.05
    @test abs(d3["heun_pkg"][1] - 2) < 0.05
end

# ---------------------------------------------------------------------------
# Stochastic: 1-D Gaussian target N(0, 1/λ), one particle.
# ---------------------------------------------------------------------------
λ = 1.0
tgt1 = GaussTarget([0.0], fill(λ, 1, 1))
x01 = fill(1.0, 1, 1)

# Each scheme is a composition of linear Gaussian substeps
#   x ← r·x + q·ξ   (ξ ~ N(0,1), one draw per substep that has q ≠ 0).
# Euler substep of length τ:  Stein (one particle): r = 1 − λτ, q = 0.
#                              Wasserstein (ULA):    r = 1 − λτ, q = √(2τ).
substeps(scheme, h) = scheme === :ULA ? [(1 - λ * h, sqrt(2h))] :
                      scheme === :SteinW ? [(1 - λ * h / 2, 0.0), (1 - λ * h, sqrt(2h)), (1 - λ * h / 2, 0.0)] :
                      scheme === :WW ? [(1 - λ * h / 4, sqrt(h / 2)), (1 - λ * h / 2, sqrt(h)), (1 - λ * h / 4, sqrt(h / 2))] :
                      error()
geometry_of(scheme) = scheme === :ULA ? Wasserstein() :
                      scheme === :SteinW ? Stein(k) ⊕ Wasserstein() :
                      scheme === :WW ? 0.5 * Wasserstein() ⊕ 0.5 * Wasserstein() : error()
# Exact SDE drift rate a in dX = −a X dt + √(2c) dW (generator sum of the terms)
drift_rate(scheme) = scheme === :ULA ? λ : scheme === :SteinW ? 2λ : λ
diffusion2(scheme) = 2.0   # all three have total diffusion coefficient 2 (= 2·0.5 + 2·0.5 for WW)

@testset "S correspondence: package one-step map = composed linear substeps" begin
    for scheme in (:ULA, :SteinW, :WW), h in (0.1, 0.013)
        ss = substeps(scheme, h)
        nz = count(s -> s[2] != 0, ss)
        ξ = [0.37, -1.21, 0.88][1:nz]
        st, _ = run_flow(geometry_of(scheme), tgt1, x01, h, 1; rng=QueueRNG(copy(ξ)))
        x = x01[1]; j = 0
        for (r, q) in ss
            if q != 0
                j += 1; x = r * x + q * ξ[j]
            else
                x = r * x
            end
        end
        @test st.particles[1] ≈ x rtol = 1e-14
    end
end

# Per-step aggregate for a scheme with ONE noise draw: X_{k+1} = R X_k + c ξ_k
function one_draw_coeffs(scheme, h)
    R = 1.0; c = 0.0
    for (r, q) in substeps(scheme, h)
        c = r * c + q        # only one q ≠ 0 in ULA / SteinW
        R = r * R
    end
    return R, c
end

# Closed-form mean-square strong error vs the exact OU solution
#   X(T) = e^{−aT} x0 + √2 ∫ e^{−a(T−u)} dW_u   (diffusion² = 2)
# for a one-draw scheme whose ξ_j = ΔW_j/√h on the j-th step.
function strong_ms_exact(scheme, n; x0=1.0)
    h = T / n; a = drift_rate(scheme)
    R, c = one_draw_coeffs(scheme, h)
    e = (R^n - exp(-a * T))^2 * x0^2
    for j in 0:(n - 1)
        p = c * R^(n - 1 - j) / sqrt(h)      # coefficient of dW on [t_j, t_{j+1}]
        t0 = j * h; t1 = (j + 1) * h
        I1 = (exp(-a * (T - t1)) - exp(-a * (T - t0))) / a
        I2 = (exp(-2a * (T - t1)) - exp(-2a * (T - t0))) / (2a)
        e += p^2 * h - 2p * sqrt(2) * I1 + 2 * I2
    end
    return sqrt(max(e, 0.0))
end

# Closed-form weak errors (mean and second moment) for any substep scheme
function weak_errors(scheme, n; x0=1.0)
    h = T / n; a = drift_rate(scheme)
    μ = x0; v = 0.0
    for _ in 1:n, (r, q) in substeps(scheme, h)
        μ = r * μ; v = r^2 * v + q^2
    end
    μex = exp(-a * T) * x0
    vex = diffusion2(scheme) / (2a) * (1 - exp(-2a * T))
    return abs(μ - μex), abs((v + μ^2) - (vex + μex^2))
end

for scheme in (:ULA, :SteinW)
    convergence_table("S_strong_exact_$(scheme)", "$(scheme): RMS |X_h(T) − X(T)| closed form", n -> strong_ms_exact(scheme, n); expected="1 (additive noise)")
end
for scheme in (:ULA, :SteinW, :WW)
    convergence_table("S_weak_mean_$(scheme)", "$(scheme): |E X_h(T) − E X(T)| closed form", n -> weak_errors(scheme, n)[1]; expected="1")
    convergence_table("S_weak_m2_$(scheme)", "$(scheme): |E X_h(T)² − E X(T)²| closed form", n -> weak_errors(scheme, n)[2]; expected="1")
end

# Monte Carlo through the package: coupled Brownian paths, error against the
# finest level n_f = 2^12 on the same path. The closed-form expectation of the
# same quantity (coarse vs fine, linear in the fine increments) is computed
# alongside; agreement within the Monte Carlo error is the correspondence test.
function coarse_vs_fine_ms(scheme, n, nf; x0=1.0)
    kk = nf ÷ n
    Rc, cc = one_draw_coeffs(scheme, T / n)
    Rf, cf = one_draw_coeffs(scheme, T / nf)
    e = (Rc^n - Rf^nf)^2 * x0^2
    for f in 0:(nf - 1)
        j = f ÷ kk
        pc = cc * Rc^(n - 1 - j) / sqrt(kk)
        pf = cf * Rf^(nf - 1 - f)
        e += (pc - pf)^2
    end
    return e
end

mc_rows = Any[]
let M = 400, nf = 2^12, rng = MersenneTwister(20261211)
    for scheme in (:ULA, :SteinW)
        ns = [2^L for L in 3:9]
        sq = zeros(length(ns), M)
        for path in 1:M
            ξf = randn(rng, nf)
            xf = run_flow(geometry_of(scheme), tgt1, x01, T, nf; rng=QueueRNG(copy(ξf)))[1].particles[1]
            for (i, n) in enumerate(ns)
                kk = nf ÷ n
                ξc = [sum(@view ξf[(b - 1) * kk + 1:b * kk]) / sqrt(kk) for b in 1:n]
                xc = run_flow(geometry_of(scheme), tgt1, x01, T, n; rng=QueueRNG(ξc))[1].particles[1]
                sq[i, path] = (xc - xf)^2
            end
        end
        for (i, n) in enumerate(ns)
            mc = mean(sq[i, :]); se = std(sq[i, :]) / sqrt(M)
            cf = coarse_vs_fine_ms(scheme, n, nf)
            z = (mc - cf) / se
            push!(mc_rows, (string(scheme), n, fmt(sqrt(mc)), fmt(sqrt(cf)), @sprintf("%.3f", z)))
        end
        rms = [sqrt(mean(sq[i, :])) for i in eachindex(ns)]
        p = observed_order(T ./ ns, rms)
        push!(summary, ("S_strong_MC_$(scheme)", "$(scheme): MC RMS vs finest, coupled paths, M=$M", @sprintf("%.6f", p), @sprintf("%.6f", pairwise_orders(rms)[end]), "1"))
        @printf("%-34s MC strong order %.4f\n", "S_strong_MC_$(scheme)", p)
    end
end
write_tsv(joinpath(OUT, "B_S_strong_MC.tsv"), ("scheme", "n_steps", "mc_rms_vs_finest", "closed_form_rms_vs_finest", "z_score_ms"), mc_rows)

@testset "S Monte Carlo agrees with closed form" begin
    for r in mc_rows
        @test abs(parse(Float64, r[5])) < 4
    end
end

# Invariant-measure bias of ULA (Lean: GI002.ula_stationary_identity):
# stationary variance v_h = 2h / (1 − (1−λh)²) = 2/(λ(2−λh)); v_h − 1/λ = h/(2−λh).
inv_rows = Any[]
for h in (0.2, 0.1, 0.05, 0.025, 0.0125)
    vh = 2h / (1 - (1 - λ * h)^2)
    push!(inv_rows, (fmt(h), fmt(vh), fmt(vh - 1 / λ), fmt(h / (2 - λ * h))))
end
write_tsv(joinpath(OUT, "B_ULA_invariant_bias.tsv"), ("h", "stationary_var", "bias", "h_over_2_minus_lambda_h"), inv_rows)

write_tsv(joinpath(OUT, "B_summary.tsv"), ("experiment", "scheme", "fitted_order_last6", "last_pairwise_order", "expected"), summary)
println("\nwrote ", joinpath(OUT, "B_summary.tsv"))
