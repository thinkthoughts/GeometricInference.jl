# RLT-GI-002A — Mathematical and implementation correspondence probe.
#
# A1  Dispatch coverage: every geometry written in README / docs/src/grammar.md /
#     docs/src/execution.md, plus algebraically valid compositions the grammar
#     admits, is compiled with GeometricSampler and stepped once through
#     AbstractMCMC.step. Outcome recorded: OK, or the exception type.
# A2  Splitting structure: a recording geometry logs the (term, substep h)
#     sequence the package's Strang / LieTrotter dispatch executes.
# A3  Documented update formulas compared with executed updates:
#     ULA, Fisher–Rao log-weight update, Bures–Wasserstein projection.
# A4  Scaling contract: ScaledGeometry weight validation.

include(joinpath(@__DIR__, "common.jl"))
using Test

const OUT = get(ENV, "GI002_OUT", joinpath(@__DIR__, "..", "results"))
mkpath(OUT)

k = SqExponentialKernel()
M3 = Matrix(2.0I, 2, 2)
tgt = GaussTarget([1.0, -1.0], [2.0 0.3; 0.3 1.0])
model = AbstractMCMC.LogDensityModel(tgt)

cases = Any[
    # (label, source, geometry thunk)
    ("Wasserstein()", "grammar ex1 / execution ex1", () -> Wasserstein()),
    ("Stein(k)", "grammar ex2", () -> Stein(k)),
    ("Wasserstein() ⊕ 0.5*FisherRao()", "README / grammar ex3 / execution ex2", () -> Wasserstein() ⊕ 0.5 * FisherRao()),
    ("(Newton()*FisherRao()) ↓ FullRankGaussian()", "grammar ex4", () -> (Newton() * FisherRao()) ↓ FullRankGaussian()),
    ("Newton()*Stein(k)", "grammar ex5", () -> Newton() * Stein(k)),
    ("(Wasserstein() ⊕ 0.5*Stein(k)) ↓ GaussianMixture(5)", "grammar ex6", () -> (Wasserstein() ⊕ 0.5 * Stein(k)) ↓ GaussianMixture(5)),
    ("CovPreconditioner()*Wasserstein()", "grammar ex7", () -> CovPreconditioner() * Wasserstein()),
    ("M*Wasserstein() ⊕ FisherRao() ⊕ Stein(k)", "grammar ex8", () -> M3 * Wasserstein() ⊕ FisherRao() ⊕ Stein(k)),
    ("Stein(MedianRBF())", "execution ex3", () -> Stein(MedianRBF())),
    ("Wasserstein() ↓ FullRankGaussian()", "execution ex4", () -> Wasserstein() ↓ FullRankGaussian()),
    ("Wasserstein() ↓ MeanFieldGaussian()", "execution.md BW section", () -> Wasserstein() ↓ MeanFieldGaussian()),
    ("Newton()*Wasserstein()", "execution ex5", () -> Newton() * Wasserstein()),
    ("Newton()*Stein(MedianRBF())", "execution ex5", () -> Newton() * Stein(MedianRBF())),
    ("(Newton()*Wasserstein()) ⊕ 0.5*FisherRao()", "execution.md Newton section", () -> (Newton() * Wasserstein()) ⊕ 0.5 * FisherRao()),
    ("(Wasserstein() ↓ FullRankGaussian()) ⊕ FisherRao()", "execution.md BW section ('composes naturally')", () -> (Wasserstein() ↓ FullRankGaussian()) ⊕ FisherRao()),
    ("Constrained(Wasserstein(), BoxConstraint)", "execution ex6 (box variant)", () -> Constrained(Wasserstein(), BoxConstraint(-3.0, 3.0))),
    ("Wasserstein() ⊕ Constrain(BoxConstraint)", "execution.md constraints", () -> Wasserstein() ⊕ Constrain(BoxConstraint(-3.0, 3.0))),
    ("MatrixPreconditioner(M)*Wasserstein()", "grammar table", () -> MatrixPreconditioner(M3) * Wasserstein()),
    ("2.0*(Wasserstein() ⊕ FisherRao())", "grammar: α*G for any G", () -> 2.0 * (Wasserstein() ⊕ FisherRao())),
    ("Constrained(Wasserstein() ⊕ FisherRao(), Box)", "grammar+constraints composition", () -> Constrained(Wasserstein() ⊕ FisherRao(), BoxConstraint(-3.0, 3.0))),
    ("Stein(Matern32Kernel())", "grammar: Stein(k::Kernel)", () -> Stein(Matern32Kernel())),
    ("Wasserstein() with integrator=Strang", "execution.md integrator table", () -> (Wasserstein(), Strang(0.01))),
    ("Wasserstein() ⊕ FisherRao() with integrator=ForwardEuler", "execution.md integrator table", () -> (Wasserstein() ⊕ FisherRao(), ForwardEuler(0.01))),
]

rows = Any[]
for (label, src, thunk) in cases
    outcome = "OK"
    detail = ""
    try
        g = thunk()
        integ = nothing
        if g isa Tuple
            g, integ = g
        end
        s = GeometricSampler(GradientFlow(g); dt=0.01, n_particles=8, integrator=integ)
        t, st = AbstractMCMC.step(MersenneTwister(1), model, s)
        t, st = AbstractMCMC.step(MersenneTwister(2), model, s, st)
        detail = all(isfinite, st.particles) && all(x -> !isnan(x), st.logweights) ? "finite state" : "NON-FINITE state"
    catch e
        outcome = string(nameof(typeof(e)))
        msg = sprint(showerror, e)
        detail = first(replace(msg, '\n' => ' ', '\t' => ' '), 160)
    end
    push!(rows, (label, src, outcome, detail))
    @printf("%-52s %-14s %s\n", label, outcome, first(detail, 70))
end
write_tsv(joinpath(OUT, "A1_dispatch_coverage.tsv"), ("geometry", "documented_in", "outcome", "detail"), rows)

# ---------------------------------------------------------------------------
# A2 Splitting structure trace
# ---------------------------------------------------------------------------
struct Rec <: GI.AbstractGeometry
    name::Symbol
end
const TRACE = Tuple{Symbol,Float64}[]
GI.required_order(::Rec) = 0
GI.step_geometry!(rng, state::GI.ParticleState, g::Rec, ℓ, int::GI.ForwardEuler, sampler) =
    (push!(TRACE, (g.name, int.dt)); state)

function trace(geom, integ)
    empty!(TRACE)
    s = GeometricSampler(GradientFlow(geom); dt=h, n_particles=1, integrator=integ)
    st = GI.ParticleState(zeros(1, 1), [0.0], 0)
    AbstractMCMC.step(MersenneTwister(0), AbstractMCMC.LogDensityModel(Flat(1)), s, st)
    return copy(TRACE)
end

h = 0.1
traces = [
    ("Strang A⊕B", trace(Rec(:A) ⊕ Rec(:B), Strang(h))),
    ("Strang A⊕B⊕C", trace(Rec(:A) ⊕ Rec(:B) ⊕ Rec(:C), Strang(h))),
    ("Strang A⊕2B", trace(Rec(:A) ⊕ 2.0 * Rec(:B), Strang(h))),
    ("LieTrotter A⊕B⊕C", trace(Rec(:A) ⊕ Rec(:B) ⊕ Rec(:C), LieTrotter(h))),
    ("default for A⊕B", trace(Rec(:A) ⊕ Rec(:B), nothing)),
]
open(joinpath(OUT, "A2_splitting_trace.txt"), "w") do io
    println(io, "# substep sequence executed by the package's SumGeometry dispatch, dt = $h")
    for (lab, tr) in traces
        println(io, rpad(lab, 22), join(["$(n)($(round(d; digits=6)))" for (n, d) in tr], " → "))
    end
end
print(read(joinpath(OUT, "A2_splitting_trace.txt"), String))

@testset "A2 splitting structure" begin
    @test traces[1][2] == [(:A, h / 2), (:B, h), (:A, h / 2)]
    @test traces[2][2] == [(:A, h / 2), (:B, h / 2), (:C, h), (:B, h / 2), (:A, h / 2)]
    @test traces[3][2] == [(:A, h / 2), (:B, 2h), (:A, h / 2)]
    @test traces[4][2] == [(:A, h), (:B, h), (:C, h)]
    @test traces[5][2] == traces[1][2]   # default integrator for a SumGeometry is Strang
end

# ---------------------------------------------------------------------------
# A3 Documented updates vs executed updates
# ---------------------------------------------------------------------------
a3 = Any[]
@testset "A3 documented update formulas" begin
    # ULA: x ← x + Δt ∇log π(x) + √(2Δt) ξ, with ξ supplied by QueueRNG
    x0 = [0.3 -1.2; 0.7 0.4]
    ξ = [0.5, -1.0, 0.25, 2.0]
    dt = 0.05
    st, _ = run_flow(Wasserstein(), tgt, x0, dt, 1; rng=QueueRNG(copy(ξ)))
    expected = similar(x0)
    for i in 1:2
        g = -(tgt.P * (x0[:, i] .- tgt.m))
        expected[:, i] = x0[:, i] .+ dt .* g .+ sqrt(2dt) .* ξ[(2i - 1):(2i)]
    end
    err = maximum(abs.(st.particles .- expected))
    push!(a3, ("ULA (docs execution.md)", fmt(err)))
    @test err < 1e-14

    # Fisher–Rao: log w ← log w + Δt(log π − log ρ̂); normalise. ρ̂ from the package's KDE.
    X = [0.1 0.9 -0.4 1.7 0.2; -0.3 0.5 1.1 -0.8 0.0]
    lw = fill(-log(5.0), 5)
    w = exp.(lw)
    logρ = GI._log_kde(X, w)
    upd = lw .+ dt .* [LogDensityProblems.logdensity(tgt, X[:, i]) - logρ[i] for i in 1:5]
    upd .-= log(sum(exp.(upd)))
    st, _ = run_flow(FisherRao(), tgt, X, dt, 1; representation=ParticleCloud(5))
    err = maximum(abs.(st.logweights .- upd))
    push!(a3, ("Fisher–Rao log-weight update (docs execution.md)", fmt(err)))
    @test err < 1e-12

    # Bures–Wasserstein projection: docs state x ← x + Δt(b + S(x − μ̂)) and
    # Σ̂' = (I+ΔtS)Σ̂(I+ΔtS)ᵀ. Compute both the documented affine update and the
    # matrix-exponential form, compare with the executed step.
    X = [0.2 1.1 -0.7 0.4 -0.1 0.9; 0.5 -0.3 0.8 -1.0 0.1 0.6]
    N = size(X, 2)
    wv = fill(1 / N, N)
    μ = X * wv
    Xc = X .- μ
    Σ = (Xc .* wv') * Xc'
    G = reduce(hcat, [-(tgt.P * (X[:, j] .- tgt.m)) for j in 1:N])
    b = G * wv
    C = (Xc .* wv') * G'
    Si = inv(Σ)
    S = Si + 0.5 * (Si * C + C' * Si)
    for dtb in (0.05, 0.4)
        doc = μ .+ dtb .* b .+ (I + dtb * S) * Xc
        expo = μ .+ dtb .* b .+ exp(dtb * Symmetric(S)) * Xc
        st, _ = run_flow(Wasserstein() ↓ FullRankGaussian(), tgt, X, dtb, 1)
        e_doc = maximum(abs.(st.particles .- doc))
        e_exp = maximum(abs.(st.particles .- expo))
        push!(a3, ("BW full-rank dt=$dtb: |executed − documented affine|", fmt(e_doc)))
        push!(a3, ("BW full-rank dt=$dtb: |executed − exp(dt S) form|", fmt(e_exp)))
        @test e_exp < 1e-10 || dtb * maximum(abs, eigvals(Symmetric(S))) > 0.5
    end
end
write_tsv(joinpath(OUT, "A3_update_formulas.tsv"), ("quantity", "max_abs_difference"), a3)
foreach(r -> println(rpad(r[1], 60), r[2]), a3)

# ---------------------------------------------------------------------------
# A4 Scaling contract
# ---------------------------------------------------------------------------
a4 = Any[]
for α in (2.0, 1e-300, 1e300, Inf, NaN, 0.0, -1.0, true)
    r = try
        g = α * Wasserstein()
        "accepted (weight=$(g.weight))"
    catch e
        "rejected ($(nameof(typeof(e))))"
    end
    push!(a4, (string(α), r))
end
write_tsv(joinpath(OUT, "A4_scaling_contract.tsv"), ("alpha", "ScaledGeometry"), a4)
foreach(r -> println(rpad(r[1], 10), r[2]), a4)
