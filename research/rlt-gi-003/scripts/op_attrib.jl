# RLT-GI-003 — operation-level attribution of the step-1 difference.
# Replays the package's `step_geometry!(…, ProjectedGeometry{Wasserstein,
# FullRankGaussian}, …)` (src/execution/projection.jl at 0cc585c) operation by
# operation on the RLT-GI-002 C5 initial particles, prints a bit-exact digest
# of every intermediate, and checks that the replay reproduces the package's
# own step bit for bit in the same process. Run under different
# OPENBLAS_CORETYPE values and diff the outputs.
# Usage: julia --project=. op_attrib.jl CASE   (cond4 | cond16)

include(joinpath(@__DIR__, "..", "..", "rlt-gi-002", "scripts", "common.jl"))
using LinearAlgebra, SHA

case = ARGS[1]
P = case == "cond16" ? Matrix(Diagonal([1e8, 1e-8])) : Matrix(Diagonal([1e2, 1e-2]))
m = [1.0, -1.0]; dt = 0.05; N = 50
tgt = GaussTarget(m, P)
X = randn(MersenneTwister(7), 2, N)

digest(x) = bytes2hex(sha256(reinterpret(UInt8, vec(collect(Float64, x)))))[1:16]
ops = Tuple{String,String,String}[]
rec(name, kind, x) = (push!(ops, (name, kind, digest(x))); x)

T = Float64
w = fill(1 / N, N)                                              # _particle_weights (uniform)
μ = rec("μ = X*w", "BLAS gemv", X * w)
Xc = rec("Xc = X .- μ", "Julia broadcast", X .- μ)
scores = rec("scores", "Julia (target)", reduce(hcat, [-(P * (X[:, j] .- m)) for j in 1:N]))
# reproduce _particle_scores exactly: it calls logdensity_and_gradient per column
scores = rec("scores (package path)", "BLAS gemv in target", GI._particle_scores(tgt, X, nothing))
wf, _ = GI._finite_score_weights(scores, w)
Xc_w = Xc .* w'
Σ = rec("Σ = Symmetric(Xc_w*Xc')", "BLAS gemm", Symmetric(Xc_w * Xc'))
scores_clean = ifelse.(isfinite.(scores), scores, zero(T))
b = rec("b = scores*wf", "BLAS gemv", scores_clean * wf)
C = rec("C = (Xc.*wf')*scores'", "BLAS gemm", (Xc .* wf') * scores_clean')
F1 = eigen(Symmetric(Matrix(Σ)))
rec("eigen(Σ).values", "LAPACK syevr", F1.values); rec("eigen(Σ).vectors", "LAPACK syevr", F1.vectors)
Σ_inv, _ = GI._spd_inv_and_invsqrt(Matrix(Σ); min_eig=T(1e-6))
rec("Σ_inv = V*D*V'", "LAPACK syevr + BLAS gemm", Σ_inv)
M = rec("M = Σ_inv*C", "BLAS gemm", Σ_inv * C)
S_mat = Symmetric(Σ_inv .+ T(0.5) .* (M .+ M'))
rec("S", "Julia broadcast", S_mat)
F = eigen(S_mat)
rec("eigen(S).values", "LAPACK syevr", F.values); rec("eigen(S).vectors", "LAPACK syevr", F.vectors)
scales = @. exp(clamp(dt * F.values, -0.5, 0.5))
rec("scales", "Julia exp", scales)
A = rec("A = W*D*W'", "BLAS gemm", F.vectors * Diagonal(scales) * F.vectors')
Δμ = dt .* b
mahal_sq = rec("mahal² = dot(Δμ, Σ_inv*Δμ)", "BLAS gemv + dot", [dot(Δμ, Σ_inv * Δμ)])
if mahal_sq[1] > 4
    Δμ .*= 2 / sqrt(mahal_sq[1])
end
rec("Δμ", "Julia", Δμ)
AX = rec("A*Xc", "BLAS gemm", A * Xc)
Xn = rec("X' = μ .+ Δμ .+ A*Xc", "Julia broadcast", μ .+ Δμ .+ AX)

# Same-process check against the package's own step
st = GI.ParticleState(copy(X), fill(-log(T(N)), N), 0)
s = GeometricSampler(GradientFlow(Wasserstein() ↓ FullRankGaussian()); dt=dt, n_particles=N)
AbstractMCMC.step(MersenneTwister(1), AbstractMCMC.LogDensityModel(tgt), s, st)
println("# coretype=$(get(ENV, "OPENBLAS_CORETYPE", "auto")) case=$case replay_equals_package_step=$(st.particles == Xn)")
for (n, k, d) in ops
    println(n, "\t", k, "\t", d)
end
