# RLT-GI-002 shared research harness.
#
# Everything in this file is independent research scaffolding. It defines
# targets with analytical solutions, a controlled RNG that lets the research
# supply the Gaussian increments the package draws, and independently
# specified test geometries. Nothing here modifies GeometricInference.
#
# Internal package functions are referenced only where the assessment needs
# to state which code path executed (e.g. `step_geometry!` for the custom
# test geometries, which plug into the package's own Strang/LieTrotter
# dispatch exactly as a downstream extension would).

using GeometricInference
using LogDensityProblems
using AbstractMCMC
using KernelFunctions
using LinearAlgebra
using Random
using Statistics
using Printf

const GI = GeometricInference

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

"""
    GaussTarget(m, P)

N(m, P⁻¹) with precision matrix `P`; supplies log density, gradient, Hessian
(capability order 2). ∇log π(x) = -P (x - m).
"""
struct GaussTarget
    m::Vector{Float64}
    P::Matrix{Float64}
end
LogDensityProblems.dimension(t::GaussTarget) = length(t.m)
LogDensityProblems.capabilities(::Type{GaussTarget}) = LogDensityProblems.LogDensityOrder{2}()
LogDensityProblems.logdensity(t::GaussTarget, x) = -0.5 * dot(x .- t.m, t.P * (x .- t.m))
LogDensityProblems.logdensity_and_gradient(t::GaussTarget, x) =
    (LogDensityProblems.logdensity(t, x), -(t.P * (x .- t.m)))
LogDensityProblems.logdensity_gradient_and_hessian(t::GaussTarget, x) =
    (LogDensityProblems.logdensity(t, x), -(t.P * (x .- t.m)), -t.P)

"""
    HalfLineExp(λ)

Exponential(λ) on x > 0, log density -Inf for x ≤ 0 (a target with bounded
support, as produced by constrained Bayesian models). Order 1.
"""
struct HalfLineExp
    λ::Float64
end
LogDensityProblems.dimension(::HalfLineExp) = 1
LogDensityProblems.capabilities(::Type{HalfLineExp}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(t::HalfLineExp, x) = x[1] > 0 ? log(t.λ) - t.λ * x[1] : -Inf
LogDensityProblems.logdensity_and_gradient(t::HalfLineExp, x) =
    (LogDensityProblems.logdensity(t, x), [x[1] > 0 ? -t.λ : 0.0])

"""
    NaNAt(inner, bad)

Wraps a target and returns NaN log density on the half-space x[1] > bad
(models with a numerically undefined region, e.g. log of a negative
argument inside user code).
"""
struct NaNAt{T}
    inner::T
    bad::Float64
end
LogDensityProblems.dimension(t::NaNAt) = LogDensityProblems.dimension(t.inner)
LogDensityProblems.capabilities(::Type{NaNAt{T}}) where {T} = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(t::NaNAt, x) =
    x[1] > t.bad ? NaN : LogDensityProblems.logdensity(t.inner, x)
LogDensityProblems.logdensity_and_gradient(t::NaNAt, x) =
    (LogDensityProblems.logdensity(t, x), LogDensityProblems.logdensity_and_gradient(t.inner, x)[2])

# ---------------------------------------------------------------------------
# Controlled RNG: the package draws `randn(rng)` (Float64) for Langevin noise
# and `rand(rng, Float64)` for systematic resampling. This RNG returns
# pre-specified standard normals in order, so Brownian paths can be coupled
# across step sizes. Any other draw is an error (so unexpected randomness is
# detected, never silently supplied).
# ---------------------------------------------------------------------------

mutable struct QueueRNG <: AbstractRNG
    z::Vector{Float64}
    pos::Int
end
QueueRNG(z::Vector{Float64}) = QueueRNG(z, 0)
function Random.randn(r::QueueRNG, ::Type{Float64})
    r.pos += 1
    r.pos <= length(r.z) || error("QueueRNG exhausted after $(length(r.z)) normals")
    return r.z[r.pos]
end
Random.randn(r::QueueRNG) = randn(r, Float64)
Random.rand(r::QueueRNG, ::Type{Float64}) = error("QueueRNG: unexpected uniform draw")

# ---------------------------------------------------------------------------
# Independently specified deterministic test geometries.
#
# LinFlow(A, mode) is the flow x' = A x applied to every particle column.
# Over a substep of length h it applies
#   :exact → exp(hA)                (exact subflow)
#   :euler → I + hA                 (forward Euler, the package's substep)
#   :rk2   → I + hA + (hA)²/2       (second-order Taylor/Heun for linear flow)
# The package's Strang dispatch calls step_geometry!(…, ForwardEuler(h), …)
# on each term of a SumGeometry; this method receives that h.
# ---------------------------------------------------------------------------

struct LinFlow <: GI.AbstractGeometry
    A::Matrix{Float64}
    mode::Symbol
end
GI.required_order(::LinFlow) = 0

function substep_matrix(A::AbstractMatrix, h::Real, mode::Symbol)
    n = size(A, 1)
    mode === :exact && return exp(h * A)
    mode === :euler && return Matrix(I, n, n) + h * A
    mode === :rk2 && return Matrix(I, n, n) + h * A + (h * A)^2 / 2
    error("unknown mode $mode")
end

function GI.step_geometry!(rng, state::GI.ParticleState, g::LinFlow, ℓ, int::GI.ForwardEuler, sampler)
    state.particles .= substep_matrix(g.A, int.dt, g.mode) * state.particles
    return state
end

# Dummy zero-order target for LinFlow (it ignores ℓ).
struct Flat
    d::Int
end
LogDensityProblems.dimension(t::Flat) = t.d
LogDensityProblems.capabilities(::Type{Flat}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.logdensity(::Flat, x) = 0.0

# ---------------------------------------------------------------------------
# Running the package through its public AbstractMCMC interface.
# ---------------------------------------------------------------------------

"""
    run_flow(geometry, target, x0, T, n; integrator=nothing, rng, representation)

Runs `n` steps of size T/n via AbstractMCMC.step starting from particles
`x0` (d × N). The initial state is constructed with the package's
initialisation (initial_params, N == 1 → exact start) where possible;
for N > 1 the jittered initialisation is overwritten with `x0` before the
first transition, which is recorded in the result.
"""
function run_flow(geometry, target, x0::AbstractMatrix, T::Real, n::Int;
                  integrator=nothing, rng=MersenneTwister(0), representation=nothing)
    dt = T / n
    sampler = GeometricSampler(GradientFlow(geometry); dt=dt, n_particles=size(x0, 2),
                               integrator=integrator, representation=representation)
    model = AbstractMCMC.LogDensityModel(target)
    GI.check_capabilities(target, sampler.flow, sampler.ad)
    state = GI.ParticleState(Matrix{Float64}(x0), fill(-log(Float64(size(x0, 2))), size(x0, 2)), 0)
    for _ in 1:n
        _, state = AbstractMCMC.step(rng, model, sampler, state)
    end
    return state, sampler
end

"""Least-squares slope of log(err) against log(h) over the given levels."""
function observed_order(hs, errs)
    x = log.(hs); y = log.(errs)
    xm = mean(x); ym = mean(y)
    return sum((x .- xm) .* (y .- ym)) / sum(abs2, x .- xm)
end

"""Pairwise orders log2(e(h)/e(h/2)) for successive halvings."""
pairwise_orders(errs) = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]

function write_tsv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, '\t'))
        for r in rows
            println(io, join(r, '\t'))
        end
    end
end

fmt(x::AbstractFloat) = @sprintf("%.9e", x)
fmt(x) = string(x)
