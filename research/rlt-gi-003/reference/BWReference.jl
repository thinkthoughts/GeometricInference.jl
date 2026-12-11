"""
    BWReference

Self-contained reference model of the clipped Bures–Wasserstein map executed by
GeometricInference.jl (`Wasserstein() ↓ FullRankGaussian()`, source pin
0cc585c, src/execution/projection.jl) for a Gaussian target N(m, P⁻¹).

Reduction. With linear scores ∇log π(x) = −P(x − m) and uniform weights, the
package's quantities depend on the particles only through μ̂ and Σ̂:

    b = −P(μ̂ − m),   C = Σ_j w_j (x_j − μ̂)(−P(x_j − m))ᵀ = −Σ̂P.

Every particle moves by the same affine map x ↦ μ̂ + Δμ + A(x − μ̂), so
(μ̂, Σ̂) ↦ (μ̂ + Δμ, AΣ̂Aᵀ) is a closed map. With R = Σ̂_reg⁻¹ (eigenvalues of
Σ̂ floored at ε_Σ = 1e-6, as in the package):

    S  = R + ½(RC + CᵀR)                     (= Σ̂⁻¹ − P when no floor is active)
    A  = W diag(exp(clamp(dt·φ_k, −½, ½))) Wᵀ, (φ, W) = eigen(S)
    Δμ = dt·b, scaled by 2/‖dt·b‖_R if ‖dt·b‖_R > 2      (Mahalanobis trust region)

Dependencies: none (LinearAlgebra only for I/Symmetric types; the eigen-
decomposition is a cyclic Jacobi method written here so the model runs in any
real number type, including BigFloat). Intended as the mathematical reference
for VIS-002; `bw_reference.js` is a line-by-line port.
"""
module BWReference

using LinearAlgebra: I, dot, norm

export BWParams, BWState, bw_step, bw_run, jacobi_eigen, metrics

struct BWParams{T}
    m::Vector{T}
    P::Matrix{T}
    dt::T
    max_log_scale::T   # ½
    max_mahal::T       # 2
    eps_sigma::T       # 1e-6
end
BWParams(m, P, dt) = (T = promote_type(eltype(m), eltype(P), typeof(dt));
    BWParams{T}(T.(m), T.(P), T(dt), T(1) / 2, T(2), T(1) / T(1_000_000)))

struct BWState{T}
    μ::Vector{T}
    Σ::Matrix{T}
end

"""Cyclic Jacobi eigendecomposition of a symmetric matrix, any real type."""
function jacobi_eigen(A0::AbstractMatrix{T}; sweeps::Int=100) where {T}
    n = size(A0, 1)
    A = Matrix{T}((A0 + A0') / 2)
    V = Matrix{T}(I, n, n)
    tol = eps(T)
    for _ in 1:sweeps
        off = zero(T)
        for p in 1:n, q in (p + 1):n
            off += A[p, q]^2
        end
        sc = zero(T)
        for i in 1:n
            sc += A[i, i]^2
        end
        off <= tol^2 * max(sc, floatmin(T)) && break
        for p in 1:(n - 1), q in (p + 1):n
            A[p, q] == 0 && continue
            θ = (A[q, q] - A[p, p]) / (2A[p, q])
            t = sign(θ) / (abs(θ) + sqrt(θ^2 + 1))
            θ == 0 && (t = one(T))
            c = 1 / sqrt(t^2 + 1)
            s = t * c
            for k in 1:n
                akp = A[k, p]; akq = A[k, q]
                A[k, p] = c * akp - s * akq
                A[k, q] = s * akp + c * akq
            end
            for k in 1:n
                apk = A[p, k]; aqk = A[q, k]
                A[p, k] = c * apk - s * aqk
                A[q, k] = s * apk + c * aqk
            end
            for k in 1:n
                vkp = V[k, p]; vkq = V[k, q]
                V[k, p] = c * vkp - s * vkq
                V[k, q] = s * vkp + c * vkq
            end
        end
    end
    return [A[i, i] for i in 1:n], V
end

spectral_fn(V, λ, f) = V * Diagonal_(f.(λ)) * V'
Diagonal_(v) = (n = length(v); D = zeros(eltype(v), n, n); for i in 1:n; D[i, i] = v[i]; end; D)

"""One step of the reduced clipped Bures–Wasserstein map."""
function bw_step(s::BWState{T}, p::BWParams{T}) where {T}
    μ, Σ = s.μ, s.Σ
    b = -(p.P * (μ .- p.m))
    C = -(Σ * p.P)
    λ, V = jacobi_eigen(Σ)
    R = spectral_fn(V, λ, x -> inv(max(x, p.eps_sigma)))
    M = R * C
    S = R + (M + M') / 2
    φ, W = jacobi_eigen(S)
    A = spectral_fn(W, φ, x -> exp(clamp(p.dt * x, -p.max_log_scale, p.max_log_scale)))
    Δμ = p.dt .* b
    q = dot(Δμ, R * Δμ)
    if isfinite(q) && q > p.max_mahal^2
        Δμ = Δμ .* (p.max_mahal / sqrt(q))
    elseif !isfinite(q)
        Δμ = zero(Δμ)
    end
    Σn = A * Σ * A'
    return BWState{T}(μ .+ Δμ, (Σn + Σn') / 2)
end

function bw_run(s::BWState, p::BWParams, n::Int; record::Bool=false)
    traj = record ? [s] : nothing
    for _ in 1:n
        s = bw_step(s, p)
        record && push!(traj, s)
    end
    return record ? traj : s
end

"""Mean error in target-std units (max over coordinates) and ‖ΣP − I‖₂ (via Jacobi)."""
function metrics(s::BWState{T}, p::BWParams{T}) where {T}
    sd = [sqrt(p.P[i, i]) for i in eachindex(p.m)]
    me = maximum(abs.((s.μ .- p.m) .* sd))
    E = s.Σ * p.P - Matrix{T}(I, length(p.m), length(p.m))
    σ, _ = jacobi_eigen(E' * E)
    return me, sqrt(maximum(abs.(σ)))
end

end # module
