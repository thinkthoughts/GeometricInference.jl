# RLT-GI-002C — Numerical stability, restricted to failure modes reachable
# through the public API: GradientFlow / GeometricSampler / AbstractMCMC.sample
# (or AbstractMCMC.step) with a LogDensityProblems target. Private functions
# are called only to explain an observed public failure, never to create one.

include(joinpath(@__DIR__, "common.jl"))
using Test

const OUT = get(ENV, "GI002_OUT", joinpath(@__DIR__, "..", "results"))
mkpath(OUT)
rows = Any[]   # (id, construction, observation, classification)

finite_state(ch) = all(t -> all(isfinite, t.particles) && all(x -> !isnan(x), t.logweights), ch)
nan_weights(ch) = any(t -> any(isnan, t.logweights), ch)

function record(id, construction, observation, cls)
    push!(rows, (id, construction, observation, cls))
    @printf("%-6s %-70s %s\n", id, first(construction, 70), observation)
end

sample_public(target, geom; n=10, dt=0.05, N=16, seed=1, kw...) =
    AbstractMCMC.sample(MersenneTwister(seed), AbstractMCMC.LogDensityModel(target),
                        GeometricSampler(GradientFlow(geom); dt=dt, n_particles=N, kw...), n;
                        progress=false)

tgt = GaussTarget([0.0, 0.0], [1.0 0.0; 0.0 1.0])

# ---------------------------------------------------------------------------
# C1 Geometry scaling
# ---------------------------------------------------------------------------
ch = sample_public(tgt, Inf * Wasserstein(); n=2)
record("C1a", "sample(Inf * Wasserstein())", "accepted; finite state after 2 steps = $(finite_state(ch)); particles[1]=$(ch[end].particles[1])", "REACHABLE: silent non-finite state")
ch = sample_public(tgt, Wasserstein() ⊕ Inf * FisherRao(); n=2)
record("C1b", "sample(Wasserstein() ⊕ Inf * FisherRao())", "NaN log-weights = $(nan_weights(ch)); ess=$(ch[end].ess)", "REACHABLE: silent NaN weights")
ch = sample_public(tgt, 1e300 * Wasserstein(); n=2, dt=1e10)
record("C1c", "sample(1e300 * Wasserstein(); dt=1e10) (finite α, α·dt overflows)", "finite state = $(finite_state(ch))", "REACHABLE: overflow of α·dt, silent")
ch = sample_public(tgt, 1e-300 * Wasserstein(); n=2, dt=1e-300)
record("C1d", "sample(1e-300 * Wasserstein(); dt=1e-300) (α·dt underflows to 0)", "finite = $(finite_state(ch)); identity step = $(ch[1].particles == ch[2].particles)", "well-defined (zero-length step)")

# ---------------------------------------------------------------------------
# C2 Integration parameters
# ---------------------------------------------------------------------------
for (lab, dt) in (("NaN", NaN), ("Inf", Inf), ("0", 0.0), ("-0.05", -0.05))
    for (gname, g) in (("Wasserstein()", Wasserstein()), ("FisherRao()", FisherRao()), ("Stein(k)", Stein(SqExponentialKernel())), ("Wasserstein() ⊕ FisherRao()", Wasserstein() ⊕ FisherRao()))
        obs = try
            c = sample_public(tgt, g; n=3, dt=dt)
            "runs; finite=$(finite_state(c)); NaN weights=$(nan_weights(c))"
        catch e
            "throws $(nameof(typeof(e)))" * (e isa DomainError ? " (sqrt of $(e.val))" : "")
        end
        cls = occursin("throws DomainError", obs) ? "REACHABLE: late low-level error" :
              occursin("finite=false", obs) || occursin("NaN weights=true", obs) ? "REACHABLE: silent non-finite" :
              lab == "-0.05" ? "REACHABLE: silent reversed-time flow" :
              lab == "0" ? "well-defined (identity)" : "observed"
        record("C2", "dt=$lab, $gname", obs, cls)
    end
end
# Negative dt with FisherRao: does KL to the target increase? (reversed flow)
let
    X = reshape(collect(range(-3, 3; length=41)), 1, 41)
    t1 = GaussTarget([0.0], fill(1.0, 1, 1))
    w_true = exp.(-0.5 .* vec(X) .^ 2); w_true ./= sum(w_true)
    kl(lw) = sum(exp.(lw) .* (lw .- log.(w_true)))
    stp, _ = run_flow(FisherRao(), t1, X, 0.5, 5; representation=ParticleCloud(41))
    stn, _ = run_flow(FisherRao(), t1, X, -0.5, 5; representation=ParticleCloud(41))
    lw0 = fill(-log(41.0), 41)
    record("C2r", "FisherRao on fixed grid, T=±0.5: discrete KL(w‖π-weights)", @sprintf("KL start %.4f, dt>0 → %.4f, dt<0 → %.4f", kl(lw0), kl(stp.logweights), kl(stn.logweights)), "negative dt moves away from π, no error")
end

# ---------------------------------------------------------------------------
# C3 Log-weight normalisation (Fisher–Rao)
# ---------------------------------------------------------------------------
he = HalfLineExp(1.0)
ch = AbstractMCMC.sample(MersenneTwister(3), AbstractMCMC.LogDensityModel(he),
    GeometricSampler(GradientFlow(FisherRao()); dt=0.1, n_particles=20), 5;
    initial_params=[-3.0], progress=false)
record("C3a", "sample(FisherRao(); initial_params=[-3]) on Exponential(1) (support x>0)", "all log π = -Inf; NaN weights=$(nan_weights(ch)); ess=$(ch[end].ess); resampled=false", "REACHABLE: silent NaN weights (GI-F02)")
ch = AbstractMCMC.sample(MersenneTwister(3), AbstractMCMC.LogDensityModel(he),
    GeometricSampler(GradientFlow(Wasserstein() ⊕ FisherRao()); dt=0.1, n_particles=20), 30;
    initial_params=[-3.0], progress=false)
record("C3b", "same with Wasserstein() ⊕ FisherRao(), 30 steps", "NaN weights at end=$(any(isnan, ch[end].logweights)); particles finite=$(all(isfinite, ch[end].particles)); NaN persists after particles enter support=$(any(isnan, ch[end].logweights) && any(>(0), ch[end].particles))", "REACHABLE: NaN is absorbing")
let N = 0, allneg = 0
    for seed in 1:4000
        # The package's default initialisation is X = randn(rng, d, N); count the
        # seeds whose initial cloud lies entirely outside the support.
        allneg += all(<=(0), randn(MersenneTwister(seed), 1, 8))
        ch = AbstractMCMC.sample(MersenneTwister(seed), AbstractMCMC.LogDensityModel(he),
            GeometricSampler(GradientFlow(FisherRao()); dt=0.1, n_particles=8), 1; progress=false)
        N += nan_weights(ch)
    end
    record("C3c", "default init (randn), N=8 particles, 4000 seeds, Exponential(1)", "NaN after first step in $N/4000 runs; initial cloud entirely in x≤0 in $allneg/4000 (P=2⁻⁸)", N == allneg ? "REACHABLE with default initialisation (exactly the all-outside seeds)" : "MISMATCH")
end
nt = NaNAt(GaussTarget([0.0], fill(1.0, 1, 1)), 2.5)
ch = AbstractMCMC.sample(MersenneTwister(5), AbstractMCMC.LogDensityModel(nt),
    GeometricSampler(GradientFlow(FisherRao()); dt=0.05, n_particles=50), 3; initial_params=[2.4], progress=false)
record("C3d", "FisherRao, initial_params=[2.4], target log density NaN for x>2.5", "NaN weights=$(nan_weights(ch))", "REACHABLE: one NaN contaminates all weights")
# The BW projection path treats the same NaN/-Inf weights differently:
@testset "C3e inconsistent handling across code paths (explanation)" begin
    st = GI.ParticleState(randn(MersenneTwister(1), 1, 5), fill(NaN, 5), 0)
    @test GI._particle_weights(st) == fill(0.2, 5)     # BW projection: silent uniform fallback
    lw = fill(-Inf, 5)
    @test all(isnan, GI._normalize_logweights!(lw))      # Fisher–Rao path: NaN
end
record("C3e", "BW projection vs Fisher–Rao on non-finite log-weights", "BW: silently uniform; FR: NaN", "inconsistent contracts")

# ---------------------------------------------------------------------------
# C4 Effective sample size and resampling
# ---------------------------------------------------------------------------
ess_rows = Any[]
let bad = 0, dup = 0
    for N in 1:2000
        lw = fill(-log(Float64(N)), N)
        e = GI._ess(lw)
        if e < N
            bad += 1
            st = GI.ParticleState(reshape(collect(1.0:N), 1, N), copy(lw), 0)
            GI._systematic_resample!(MersenneTwister(N), st)
            u = length(unique(st.particles))
            dup += (u < N)
        end
    end
    record("C4a", "uniform weights, N=1…2000: ESS computed < N (round-off)", "$bad of 2000 N values; of those, systematic resampling of uniform weights lost a particle in $dup", "ess_threshold=1 resamples uniform clouds")
end
ch = AbstractMCMC.sample(MersenneTwister(1), AbstractMCMC.LogDensityModel(tgt),
    GeometricSampler(GradientFlow(Wasserstein() ⊕ FisherRao()); dt=0.05, n_particles=64, ess_threshold=1.0), 20; progress=false)
record("C4b", "ess_threshold=1.0, Wasserstein ⊕ FisherRao, N=64", "min/max ESS reported: $(round(minimum(t.ess for t in ch); digits=3)) / $(round(maximum(t.ess for t in ch); digits=3)) (resample every step)", "within spec [1,N]")
ch = sample_public(tgt, FisherRao(); n=5, dt=1e4, N=64)
record("C4c", "FisherRao dt=1e4 (weight collapse)", "ESS in [1,N] = $(all(t -> 1 - 1e-12 <= t.ess <= 64 + 1e-9, ch)); finite=$(finite_state(ch))", "stable")

# ---------------------------------------------------------------------------
# C5 Covariance conditioning — Bures–Wasserstein projection
# Fixed point analysis for a Gaussian target N(m, P⁻¹): C = −Σ̂P, so
# S = Σ̂⁻¹ − ½(P + Σ̂⁻¹PΣ̂ … ) and S = 0, b = 0 ⇔ Σ̂ = P⁻¹, μ̂ = m (for N ≥ d+1).
# ---------------------------------------------------------------------------
function bw_run(P, m, N, steps, dt; family=FullRankGaussian(), seed=7)
    d = length(m)
    t = GaussTarget(m, P)
    X = randn(MersenneTwister(seed), d, N)
    st, _ = run_flow(Wasserstein() ↓ family, t, X, dt * steps, steps)
    w = fill(1 / N, N)
    μ = st.particles * w
    Xc = st.particles .- μ
    Σ = (Xc .* w') * Xc'
    return μ, Σ, st
end
relcov(Σ, P) = opnorm(Σ * P - I) # 0 at the exact fixed point
c5 = Any[]
for (lab, P, m, N, steps, dt) in (
        ("well-conditioned d=2", [2.0 0.5; 0.5 1.0], [1.0, -1.0], 50, 400, 0.05),
        ("cond 1e4 d=2, dt·λmax=5", Matrix(Diagonal([1e2, 1e-2])), [1.0, -1.0], 50, 20000, 0.05),
        ("cond 1e4 d=2, dt·λmax=0.5", Matrix(Diagonal([1e2, 1e-2])), [1.0, -1.0], 50, 200000, 0.005),
        ("cond 1e8 d=2, dt·λmax=500", Matrix(Diagonal([1e4, 1e-4])), [1.0, -1.0], 50, 20000, 0.05),
        ("cond 1e16 d=2, dt·λmax=5e6", Matrix(Diagonal([1e8, 1e-8])), [1.0, -1.0], 50, 4000, 0.05),
        ("d=5, N=4 (N ≤ d)", Matrix(1.0I, 5, 5), zeros(5), 4, 400, 0.05),
        ("d=5, N=6 (N = d+1)", Matrix(1.0I, 5, 5), zeros(5), 6, 400, 0.05),
    )
    μ, Σ, st = bw_run(P, m, N, steps, dt)
    me = maximum(abs.((μ .- m) .* sqrt.(diag(P))))   # mean error in target std units
    ce = relcov(Σ, P)
    push!(c5, (lab, N, steps, dt, fmt(me), fmt(ce), rank(Σ; rtol=1e-10), all(isfinite, st.particles)))
    @printf("C5     %-28s mean err (σ units) %.3e  ‖ΣP−I‖ %.3e  rank %d\n", lab, me, ce, rank(Σ; rtol=1e-10))
end
write_tsv(joinpath(OUT, "C5_bw_conditioning.tsv"), ("case", "N", "steps", "dt", "mean_err_std_units", "opnorm_SigmaP_minus_I", "rank_Sigma", "finite"), c5)
record("C5", "Wasserstein() ↓ FullRankGaussian() conditioning sweep", "see C5_bw_conditioning.tsv", "see table")

# Stability threshold of the projected flow on N(0, 1/p), 1-D, N = 50.
# Linearising the covariance update σ²' = σ² exp(2 dt S), S = 1/σ² − p, about
# σ² = 1/p gives the amplification 1 − 2 dt p (Lean: GI002.bw_linear_amp):
# stable iff 0 < dt·p < 1. The mean update is forward Euler, stable iff dt·p < 2.
c5t = Any[]
for dtp in (0.5, 0.9, 0.99, 1.01, 1.1, 1.5, 1.9, 2.1, 3.0)
    p = 1.0
    μ, Σ, _ = bw_run(fill(p, 1, 1), [0.0], 50, 3000, dtp / p)
    # also the spread of σ² over the last 4 steps (cycle detection)
    t = GaussTarget([0.0], fill(p, 1, 1))
    st = GI.ParticleState(randn(MersenneTwister(7), 1, 50), fill(-log(50.0), 50), 0)
    s = GeometricSampler(GradientFlow(Wasserstein() ↓ FullRankGaussian()); dt=dtp / p, n_particles=50)
    v = Float64[]
    for i in 1:3004
        _, st = AbstractMCMC.step(MersenneTwister(i), AbstractMCMC.LogDensityModel(t), s, st)
        i > 3000 && push!(v, var(vec(st.particles); corrected=false) * p)
    end
    push!(c5t, (dtp, fmt(abs(Σ[1] * p - 1)), fmt(abs(μ[1]) * sqrt(p)), join([@sprintf("%.6f", x) for x in v], ",")))
    @printf("C5t    dt·p=%-5.2f |σ²p−1|=%.3e  |μ|√p=%.3e  last σ²p: %s\n", dtp, abs(Σ[1] * p - 1), abs(μ[1]) * sqrt(p), join([@sprintf("%.4f", x) for x in v], ", "))
end
write_tsv(joinpath(OUT, "C5_bw_stability_threshold.tsv"), ("dt_times_p", "abs_sigma2p_minus_1", "abs_mean_err_std", "sigma2p_last4"), c5t)
record("C5t", "BW projection on N(0,1/p): sweep of dt·p", "see C5_bw_stability_threshold.tsv", "REACHABLE: non-convergent cycles above threshold")

# Stiff mean: the trust region caps |Δμ| at 2 posterior std (Mahalanobis); with
# dt·λ_max ≫ 2 forward Euler on the mean overshoots. Record the late-time
# mean trajectory in the stiff coordinate.
let P = Matrix(Diagonal([1e4, 1.0])), m = [1.0, 0.0]
    t = GaussTarget(m, P)
    X = randn(MersenneTwister(11), 2, 40)
    st = GI.ParticleState(X, fill(-log(40.0), 40), 0)
    s = GeometricSampler(GradientFlow(Wasserstein() ↓ FullRankGaussian()); dt=0.05, n_particles=40)
    traj = Float64[]
    for i in 1:200
        _, st = AbstractMCMC.step(MersenneTwister(i), AbstractMCMC.LogDensityModel(t), s, st)
        push!(traj, (mean(st.particles[1, :]) - 1.0) * 100)   # in target std units (σ = 0.01)
    end
    write_tsv(joinpath(OUT, "C5_stiff_mean_trajectory.tsv"), ("step", "mean_err_std_units"), [(i, fmt(v)) for (i, v) in enumerate(traj)])
    record("C5s", "BW projection, P=diag(1e4,1), dt=0.05 (dt·λ=500), mean in stiff coord.", @sprintf("last 4 steps (σ units): %s", join([@sprintf("%.3g", v) for v in traj[end-3:end]], ", ")), "REACHABLE: stiff mean oscillation (trust region bounds it)")
end

# ---------------------------------------------------------------------------
# C6 Explicit-Euler substep stability inside Strang (one-particle Stein)
# Amplification for x' = −(α+β)λx: g(z) = (1 − αz/2)²(1 − βz), z = λh.
# ---------------------------------------------------------------------------
g(z; α=1.0, β=0.5) = (1 - α * z / 2)^2 * (1 - β * z)
zs = range(0, 6; length=60001)
zc = zs[findfirst(z -> abs(g(z)) > 1, zs)]
let λ = 100.0, P = fill(λ, 1, 1), t = GaussTarget([0.0], P)
    for z in (zc - 0.05, zc + 0.05)
        st, _ = run_flow(Stein(SqExponentialKernel()) ⊕ 0.5 * Stein(SqExponentialKernel()), t, fill(1.0, 1, 1), 200 * z / λ, 200)
        record("C6", @sprintf("Strang Stein⊕0.5Stein, λh=%.3f (critical %.4f)", z, zc), @sprintf("|x_200| = %.3e", abs(st.particles[1])), z < zc ? "bounded" : "explicit-Euler instability (expected)")
    end
end

write_tsv(joinpath(OUT, "C_stability.tsv"), ("id", "construction", "observation", "classification"), rows)

@testset "C confirmations" begin
    @test !finite_state(sample_public(tgt, Inf * Wasserstein(); n=1))
    @test nan_weights(AbstractMCMC.sample(MersenneTwister(3), AbstractMCMC.LogDensityModel(he),
        GeometricSampler(GradientFlow(FisherRao()); dt=0.1, n_particles=20), 2; initial_params=[-3.0], progress=false))
    @test_throws DomainError sample_public(tgt, Wasserstein(); n=1, dt=-0.05)
end
