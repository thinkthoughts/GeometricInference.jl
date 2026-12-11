# Regression tests for numerical contracts of scaling, log-weight normalisation,
# step sizes and splitting order.

using Test
using Random
using LinearAlgebra
using AbstractMCMC
using LogDensityProblems
using KernelFunctions
using GeometricInference

const GIR = GeometricInference

# N(m, P⁻¹), capability order 1
struct RegGauss
    m::Vector{Float64}
    P::Matrix{Float64}
end
LogDensityProblems.dimension(t::RegGauss) = length(t.m)
LogDensityProblems.capabilities(::Type{RegGauss}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(t::RegGauss, x) = -0.5 * dot(x .- t.m, t.P * (x .- t.m))
function LogDensityProblems.logdensity_and_gradient(t::RegGauss, x)
    return (LogDensityProblems.logdensity(t, x), -(t.P * (x .- t.m)))
end

# Exponential(1) on x > 0: log density -Inf on x ≤ 0
struct RegHalfLine end
LogDensityProblems.dimension(::RegHalfLine) = 1
LogDensityProblems.capabilities(::Type{RegHalfLine}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.logdensity(::RegHalfLine, x) = x[1] > 0 ? -x[1] : -Inf

# Log density NaN for x > 0
struct RegNaN end
LogDensityProblems.dimension(::RegNaN) = 1
LogDensityProblems.capabilities(::Type{RegNaN}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.logdensity(::RegNaN, x) = x[1] > 0 ? NaN : -0.5 * x[1]^2

# Records the (term, substep) sequence executed by the SumGeometry dispatch
struct RegRecord <: GIR.AbstractGeometry
    name::Symbol
    log::Vector{Tuple{Symbol,Float64}}
end
GIR.required_order(::RegRecord) = 0
function GIR.step_geometry!(rng, state::GIR.ParticleState, g::RegRecord, ℓ, int::GIR.ForwardEuler, sampler)
    push!(g.log, (g.name, int.dt))
    return state
end

@testset "Regression" begin
    @testset "geometry weights are finite and positive" begin
        @test_throws ArgumentError Inf * Wasserstein()
        @test_throws ArgumentError NaN * FisherRao()
        @test_throws ArgumentError 0.0 * Wasserstein()
        @test_throws ArgumentError -1.0 * Wasserstein()
        @test (1e300 * Wasserstein()).weight == 1e300
        @test (1e-300 * FisherRao()).weight == 1e-300
    end

    @testset "step sizes are finite and positive" begin
        flow = GradientFlow(Wasserstein() ⊕ FisherRao())
        for dt in (NaN, Inf, -Inf, 0.0, -0.05)
            @test_throws ArgumentError GeometricSampler(flow; dt=dt)
            @test_throws ArgumentError GeometricSampler(flow; integrator=Strang(dt))
        end
        @test GeometricSampler(flow; dt=0.05).integrator == Strang(0.05)
    end

    @testset "log-weight normalisation reports undefined weights" begin
        @test_throws DomainError GIR._normalize_logweights!(fill(-Inf, 4))
        @test_throws DomainError GIR._normalize_logweights!([0.0, NaN, 1.0])
        @test_throws DomainError GIR._normalize_logweights!([0.0, Inf])
        lw = GIR._normalize_logweights!([0.0, -Inf, log(3.0)])
        @test sum(exp.(lw)) ≈ 1.0
        @test exp(lw[3]) ≈ 0.75

        # Reachable through sampling: every particle outside the target's support
        sampler = GeometricSampler(GradientFlow(FisherRao()); dt=0.1, n_particles=20)
        @test_throws DomainError AbstractMCMC.sample(
            MersenneTwister(3), AbstractMCMC.LogDensityModel(RegHalfLine()), sampler, 2;
            initial_params=[-3.0], progress=false,
        )
        # A NaN log density at one particle
        @test_throws DomainError AbstractMCMC.sample(
            MersenneTwister(5), AbstractMCMC.LogDensityModel(RegNaN()), sampler, 2;
            initial_params=[0.0], progress=false,
        )
    end

    @testset "Strang substep sequence" begin
        trace = Tuple{Symbol,Float64}[]
        g = RegRecord(:A, trace) ⊕ RegRecord(:B, trace) ⊕ 2.0 * RegRecord(:C, trace)
        s = GeometricSampler(GradientFlow(g); dt=0.1, n_particles=1)
        st = GIR.ParticleState(zeros(1, 1), [0.0], 0)
        AbstractMCMC.step(MersenneTwister(0), AbstractMCMC.LogDensityModel(RegHalfLine()), s, st)
        @test trace == [(:A, 0.05), (:B, 0.05), (:C, 0.2), (:B, 0.05), (:A, 0.05)]
    end

    @testset "Strang with forward-Euler substeps is first order" begin
        # One particle under Stein(k) follows x' = ∇log π(x) exactly; on N(m, P⁻¹)
        # Stein(k) ⊕ 0.5*Stein(k) is the linear flow x' = -1.5 P (x - m).
        P = [2.0 0.6; 0.6 1.0]
        m = [0.5, -1.0]
        x0 = [2.0, 1.5]
        target = RegGauss(m, P)
        exact = m .+ exp(-1.5 * P) * (x0 .- m)
        k = SqExponentialKernel()
        errs = map((64, 128, 256, 512)) do n
            s = GeometricSampler(GradientFlow(Stein(k) ⊕ 0.5 * Stein(k)); dt=1 / n, n_particles=1)
            st = GIR.ParticleState(reshape(copy(x0), 2, 1), [0.0], 0)
            for _ in 1:n
                _, st = AbstractMCMC.step(MersenneTwister(0), AbstractMCMC.LogDensityModel(target), s, st)
            end
            norm(vec(st.particles) .- exact)
        end
        orders = [log2(errs[i] / errs[i + 1]) for i in 1:3]
        @test all(o -> 0.95 < o < 1.05, orders)
    end
end
