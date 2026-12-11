# VIS-002 reference model — clipped Bures–Wasserstein stability

Mathematical reference for an interactive demonstration of the
`Wasserstein() ↓ FullRankGaussian()` update executed by GeometricInference.jl
(source pin `0cc585c`). Two equivalent implementations:

| File | Use |
|---|---|
| `BWReference.jl` | Julia, generic number type (Float64, BigFloat); the research reference |
| `bw_reference.js` | JavaScript port for the visualisation; no dependencies |
| `vis002_vectors.json` | test vectors from the Julia reference (8 cases) |
| `test_bw_reference.js` | `node reference/test_bw_reference.js` checks the port against the vectors |

## State and map

Target N(m, P⁻¹). State: mean μ and covariance Σ of the particle cloud
(for N ≥ d+1 particles the package's update depends on the particles only
through μ and Σ, and moves every particle by the same affine map; RLT-GI-003 B1
confirms agreement with the package to ≤ 1.8e-15 relative in stable regimes).

    b  = −P(μ − m)                        C = −ΣP
    R  = Σ_reg⁻¹, eigenvalues of Σ floored at ε_Σ = 1e-6
    S  = R + ½(RC + CᵀR)                  (= Σ⁻¹ − P when the floor is inactive)
    A  = W diag(exp(clamp(dt·φ, −½, ½))) Wᵀ,  (φ, W) = eig(S)
    Δμ = dt·b, rescaled to length 2 in the R-norm if longer
    μ' = μ + Δμ                           Σ' = AΣAᵀ

The covariance recursion is autonomous (S depends on Σ only); the mean is
driven by Σ through the trust region.

## Regimes a visualisation can show

Write x = dt·p for an eigenvalue p of P, u = σ²p for the variance along it.

| Regime | Condition | Behaviour | Evidence |
|---|---|---|---|
| Locally stable | dt·λmax(P) < 1 | converges to μ = m, Σ = P⁻¹; multipliers 1 − dt·pᵢ (mean), 1 − dt(pᵢ+pⱼ) (covariance) | B3 (Jacobian vs formula ≤ 4.4e-16), Lean `local_stability_iff` |
| Flip bifurcation | x = 1 | covariance multiplier −1; 2-cycle amplitude ≈ 1.7·√(x − 1) just above | B4 flip table |
| Clipped 2-cycle | x large enough that the clip engages | u alternates by the factor e exactly; the cycle is **neutral** (multiplier e·e⁻¹ = 1), so its values depend on the start | B4 scan, C1 seed ensemble (ratio 2.718282 for 20 seeds) |
| Mean instability | x > 2 | the mean leaves the fixed point; with the trust region it stays bounded and can be chaotic (λ ≈ 0.53 per step at P = diag(100, 0.01), dt = 0.05) | B2 precision ladder |
| Invariant envelope | always (diagonal P) | \|eᵢ'\| ≤ max(\|eᵢ\|, 2√Σ_reg,ii) | Lean `capped_step_invariant`, `trajectory_bound`; checked on 3,000 package steps |
| Floor-driven divergence | target variance below ε_Σ with dt·λmax ≫ 1 | correlation → 1, Σ rank 1, unbounded growth; bounded with the floor set to 0 | B4 cond-1e16 mechanism |

## What agrees across implementations, and what cannot

In a chaotic regime any two correct Float64 implementations (different BLAS
kernels, Julia vs JavaScript) agree for roughly 53·ln2/λ ≈ 65 steps and then
separate. The test vectors encode this: stable cases are matched at every step
(rtol 1e-10); chaotic cases are matched for 20 steps, and afterwards only the
covariance (determined) and the invariant envelope are checked. Example from
the vectors: x = 3.0, 300 steps — terminal mean error 1.42 (JS) vs 0.163
(Julia), both inside the envelope. A demonstration that wants to show this can
run two copies with a one-ULP difference in μ₀ and plot their separation.

## Suggested controls

dt (log slider spanning dt·λmax ∈ [0.1, 10]), the eigenvalues of P (condition
number 1 … 1e8), the initial μ₀ and Σ₀, ε_Σ (to show the floor's role), and a
"perturb by one ULP" button. Suggested readouts: the five local multipliers
against the unit interval, u over time per eigen-direction, the mean error
against its envelope, and the separation of the perturbed twin on a log axis.
