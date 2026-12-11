# RLT-GI-003 reproducibility criteria (pre-registered)

These criteria were written and committed, together with `classify.jl`,
`classification.tsv` and `compare_v2.jl`, **before** they were applied to any
environment variant, to the VPS-reported values or to any corrupted result
set. The commit that introduces this file is the pre-registration point;
later commits apply the criteria and leave this file and its constants
unchanged.

## 1. Scope

The criteria decide whether a result directory produced by the RLT-GI-002
scripts in one Float64 environment reproduces the committed RLT-GI-002
results. They cover all 31 result files. Float32 or other precisions are
different computations and are out of scope.

## 2. Cell classes

Every numeric cell gets one class, computed by `classify.jl` from the
experiment definition and the reference model (`reference/BWReference.jl`),
never from any result file.

| Class | Meaning | Rule |
|---|---|---|
| DETERMINED | Float64 rounding cannot move the value beyond the tolerance | `isapprox(fresh, committed; rtol=1e-6, atol=1e-12)` |
| DETERMINED_BY_ENSEMBLE | outside the reference domain (N ≤ d); 1-ULP input ensemble on the package spreads ≤ 1e-8 relative | same rule as DETERMINED |
| CHAOTIC_BOUNDED | positive finite-time Lyapunov exponent; the terminal value is undetermined, but an invariant interval exists | both values finite and in `[0, B]`, B from §4 |
| DIVERGENT | the map diverges in 256-bit arithmetic as well as Float64 | both values non-finite or `≥ 1e3 ×` the metric at step 0 (§5); rank cell exact |
| UNDETERMINED | positive exponent and no invariant derived | NOT COMPARED (reported, never counted as a pass) |

Cells in files without classification entries (the 28 files outside the
Bures–Wasserstein sweep, text cells, integer and boolean cells) keep the
RLT-GI-002 rules: text exact; numbers `rtol 1e-6, atol 1e-12`. The RLT-GI-002
"volatile" exemptions (any |value| > 1e20; ±3 for
`C5_stiff_mean_trajectory.tsv`) are **withdrawn**: they were set without a
derivation. That trajectory is classified like every other cell.

## 3. DETERMINED vs not: predicted Float64 sensitivity

For each configuration (P, m, N, steps n, dt, seed) the reduced map is run at
256 and 512 bits from the exact initial particles. The separation d_k gives a
finite-time exponent λ: if d reaches 1e-3 at step k, λ = ln(1e-3/2⁻²⁵⁶)/k;
otherwise λ is the log-slope over the second half of a 1,500-step window,
counted as positive only if d grows by ≥ 10³ over it. The predicted relative
sensitivity of a Float64 run is

    κ = exp(max(λ, 0)·n) · n · c · u,   u = 2⁻⁵³, c = 64,

and a cell is DETERMINED iff κ ≤ 1e-7 (one tenth of the comparison tolerance).
The constant c bounds the per-step relative rounding of (μ̂, Σ̂); the measured
step-1 differences across five OpenBLAS kernels are 1–5 ULP (A1), well
inside c. Mean and covariance get separate exponents because the covariance
recursion is autonomous (S depends on Σ̂ only).

Reference-model domain: Σ̂ nonsingular (N ≥ d+1). Outside it, sensitivity is
measured on the package by 8 one-ULP input perturbations on one host and one
kernel; spread ≤ 1e-8 relative gives DETERMINED_BY_ENSEMBLE.

## 4. Invariant bound for CHAOTIC_BOUNDED mean errors

Lemma (Lean `GI003.capped_step_invariant`). For diagonal P, coordinate i, mean
error eᵢ = μ̂ᵢ − mᵢ: the executed update is eᵢ' = eᵢ − Δᵢ with Δᵢ = c·dt·pᵢ·eᵢ,
c ∈ (0, 1] the common trust-region factor, so Δᵢ has the sign of eᵢ; and
|Δᵢ| ≤ 2√(Σ_reg,ii) because Δᵀ Σ_reg⁻¹ Δ ≤ 4 implies Δᵢ² ≤ 4 Σ_reg,ii for any
SPD Σ_reg. Hence |eᵢ'| ≤ max(|eᵢ|, 2√(Σ_reg,ii)), and by induction

    |eᵢ,ₙ| ≤ max(|eᵢ,ⱼ|, 2 · max_{j≤k<n} √(Σ_reg,k,ii))     for every j.

In target-std units (×√pᵢ) with Σ_reg,ii ≤ Σ̂ᵢᵢ + ε_Σ: B = max over i of
M_i(j*) where M_i(j) = 2·max_{k≥j} √(uᵢ,ₖ + ε_Σ pᵢ) along the reference
(the covariance is DETERMINED in every CHAOTIC_BOUNDED row), and j* is the
latest step at which (a) the reference trajectory satisfies eᵢ,ⱼ ≤ M_i(j)(1 − 1e-3),
and (b) κ at step j is ≤ 1e-7, so every Float64 environment is still on the
reference trajectory there. B is stored ×(1 + 1e-6).

## 5. DIVERGENT

Class requires: Float64 reference non-finite or covariance metric ≥ 10³ × its
step-0 value, and the same growth in 256-bit arithmetic (so divergence is a
property of the map, not of rounding). Rule: each run's mean and covariance
metrics are non-finite or ≥ 10³ × the step-0 metric (computed exactly from the
deterministic initial particles), and the rank cell matches exactly. The factor
10³ is a pre-declared margin of three decades.

## 6. Verdicts

Per cell: PASS (DETERMINED rule), PASS_INVARIANT (CHAOTIC_BOUNDED or DIVERGENT
rule; both committed and fresh values must satisfy it), NOT_COMPARED
(UNDETERMINED), FAIL, MISSING. A directory reproduces iff it has no FAIL and no
MISSING. NOT_COMPARED cells are listed in every report.

## 7. Detection limits (stated in advance)

* DETERMINED cells: corruptions below rtol 1e-6 (or below atol 1e-12 for
  near-zero cells) are undetectable by design.
* CHAOTIC_BOUNDED cells: any value inside [0, B] is accepted; corruption is
  detected only if it leaves the interval or is non-finite.
* DIVERGENT cells: any value ≥ 10³ × step-0 is accepted.
