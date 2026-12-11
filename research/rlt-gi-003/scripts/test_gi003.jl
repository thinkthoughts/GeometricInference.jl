# RLT-GI-003 — regression tests for the research claims.
# Run: julia --project=. scripts/test_gi003.jl
include(joinpath(@__DIR__, "..", "..", "rlt-gi-002", "scripts", "common.jl"))
include(joinpath(@__DIR__, "..", "reference", "BWReference.jl"))
using .BWReference, Test, LinearAlgebra

const HERE = joinpath(@__DIR__, "..")
emp(X) = (N = size(X, 2); μ = vec(sum(X; dims=2)) / N; Xc = X .- μ; (μ, (Xc * Xc') / N))

function package_states(P, m, N, n, dt; seed=7)
    X = randn(MersenneTwister(seed), length(m), N)
    st = GI.ParticleState(copy(X), fill(-log(Float64(N)), N), 0)
    s = GeometricSampler(GradientFlow(Wasserstein() ↓ FullRankGaussian()); dt=dt, n_particles=N)
    model = AbstractMCMC.LogDensityModel(GaussTarget(m, P))
    out = [emp(X)]
    for i in 1:n
        _, st = AbstractMCMC.step(MersenneTwister(i), model, s, st)
        push!(out, emp(st.particles))
    end
    return out
end

@testset "RLT-GI-003" begin
    @testset "reduced model = package (stable regime)" begin
        for (P, dt) in ((Matrix(Diagonal([1e2, 1e-2])), 0.005), ([2.0 0.7; 0.7 1.0], 0.2))
            m = [1.0, -1.0]
            ps = package_states(P, m, 50, 200, dt)
            s = BWState(ps[1]...)
            p = BWParams(m, P, dt)
            for k in 1:200
                s = bw_step(s, p)
                @test maximum(abs.(s.μ .- ps[k + 1][1])) <= 1e-12 * max(1, maximum(abs, ps[k + 1][1]))
                @test maximum(abs.(s.Σ .- ps[k + 1][2])) <= 1e-12 * maximum(abs, ps[k + 1][2])
            end
        end
    end

    @testset "package obeys the capped-step lemma at every step (chaotic regime)" begin
        P = Matrix(Diagonal([1e2, 1e-2])); m = [1.0, -1.0]
        ps = package_states(P, m, 50, 3000, 0.05)
        for k in 1:3000, i in 1:2
            ek = abs(ps[k][1][i] - m[i]); ek1 = abs(ps[k + 1][1][i] - m[i])
            cap = 2sqrt(ps[k][2][i, i] + 1e-6)
            @test ek1 <= max(ek, cap) * (1 + 1e-12) + 1e-15
        end
    end

    @testset "local multipliers (dt·λmax < 1 ⇔ locally stable)" begin
        for (P, dt) in ((Matrix(Diagonal([2.0, 0.5])), 0.3), ([3.0 -1.0; -1.0 2.0], 0.31))
            pe = eigvals(Symmetric(P))
            pred = sort([1 - dt * pe[1], 1 - dt * pe[2], 1 - 2dt * pe[1], 1 - dt * sum(pe), 1 - 2dt * pe[2]])
            J = setprecision(BigFloat, 256) do
                T = BigFloat; p = BWParams(T.([0.3, -0.2]), T.(P), T(dt)); Σs = inv(T.(P))
                pk(s) = [s.μ; s.Σ[1, 1]; s.Σ[1, 2]; s.Σ[2, 2]]
                up(v) = BWState(v[1:2], [v[3] v[4]; v[4] v[5]])
                z = [T(0.3), T(-0.2), Σs[1, 1], Σs[1, 2], Σs[2, 2]]; h = T(10)^-40
                Float64.(reduce(hcat, [(pk(bw_step(up(z + h * (1:5 .== k)), p)) - pk(bw_step(up(z - h * (1:5 .== k)), p))) / 2h for k in 1:5]))
            end
            @test sort(real.(eigvals(J))) ≈ pred atol = 1e-12
            @test (maximum(abs, pred) < 1) == (dt * maximum(pe) < 1)
        end
    end

    @testset "kernel attribution recorded" begin
        A1 = readlines(joinpath(HERE, "results", "A1_perturbation_matrix.tsv"))
        sky = only(filter(l -> startswith(l, "cond4_dt05\tct_SkylakeX"), A1))
        @test occursin("mean_err=1.1246504253320033", sky)            # = VPS 1.124650425
        sky16 = only(filter(l -> startswith(l, "cond16\tct_SkylakeX"), A1))
        @test occursin("mean_err=5.62950864501257e15", sky16) && occursin("cov_err=4.352736010852233e28", sky16)
        for l in filter(l -> occursin("cpu_generic", l) || occursin("p_blas", l), A1)
            @test split(l, '\t')[3] == "0"                                  # bit-identical trajectories
        end
    end

    @testset "comparators: GI-002 failure preserved; v2 verdicts" begin
        function runcap(cmd)
            io = IOBuffer()
            p = run(pipeline(ignorestatus(cmd); stdout=io, stderr=devnull))
            return p.exitcode, String(take!(io))
        end
        gi2 = joinpath(HERE, "..", "rlt-gi-002")
        code, out = runcap(`julia $(joinpath(gi2, "scripts", "compare_results.jl")) $(joinpath(gi2, "results")) $(joinpath(HERE, "results", "A3_gi002_under_skylakex"))`)
        @test code == 1 && occursin("compared 31 result files, 2 differing", out)     # RLT-GI-002 rule: unchanged failure
        code, out = runcap(`julia $(joinpath(HERE, "criteria", "compare_v2.jl")) $(joinpath(gi2, "results")) $(joinpath(HERE, "results", "A3_gi002_under_skylakex"))`)
        @test code == 0 && occursin("VERDICT=REPRODUCES", out)
        code, out = runcap(`julia $(joinpath(HERE, "scripts", "gi003e_corruption.jl")) $(joinpath(gi2, "results")) $(tempname())`)
        @test code == 0 && occursin("ALL CASES AS EXPECTED", out)
    end

    @testset "GI-002 evidence untouched" begin
        man = joinpath(HERE, "..", "rlt-gi-002", "MANIFEST.sha256")
        @test success(Cmd(`sha256sum -c --quiet MANIFEST.sha256`; dir=dirname(man)))
    end
end
