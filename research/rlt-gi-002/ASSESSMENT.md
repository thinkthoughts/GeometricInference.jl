# RLT-GI-002 — Independent Geometric Inference Verification

| | |
|---|---|
| Repository | https://github.com/thinkthoughts/GeometricInference.jl (fork of planning-with-geometry/GeometricInference.jl) |
| Source pin | `0cc585c02901127158d99c9e9a4d58e6975963c8` |
| Research branch | `rlt-gi-002` (this directory only; `src/`, `test/`, `docs/`, `ext/`, `Project.toml` byte-identical to the pin) |
| Proposal branch | `rlt-gi-002-upstream-proposal` (one commit on the pin; for review, not submitted upstream) |
| Julia | 1.13.3; upstream test environment `test/Manifest.toml` as pinned; research environment `research/rlt-gi-002/Manifest.toml` |
| Lean | `leanprover/lean4:v4.34.0-rc2`, core only |
| RLT kernel | thinkthoughts/rlt `6514e29a59e2805b7feded176763318afe05b1d5`, axiom set PEANO-ARITH |
| Status | Research evidence for review. Research acceptance and upstream submission both pending review. |

Each result below carries one evidence class:

- **[F] formal** — proved by Lean's kernel or the RLT kernel about integer/natural-number statements.
- **[C] implementation correspondence** — an executed package path compared with an explicit formula, to floating-point precision.
- **[N] numerical** — an observed convergence order, threshold or failure, reproducible by `replay.sh`.
- **[P] proposed** — a change on the proposal branch, separate from the evidence.

Formal results here concern polynomials and inequalities. The connection to the package is always a separate [C] result. A successful compile establishes the [F] statement only.

## Existing evidence, re-established

| Item | Prior statement | This assessment |
|---|---|---|
| Baseline | 68/68 on the independent VPS | 68/68 at the pin, Julia 1.13.3, pinned test Manifest (`results/baseline_pkg_test.log`) [N] |
| GI-F01 | `Inf` geometry scaling accepted | Reproduced. It is reachable through `sample`: `Inf * Wasserstein()` gives NaN particles; `Wasserstein() ⊕ Inf * FisherRao()` gives NaN log-weights (C1a, C1b) [N] |
| GI-F02 | all `-Inf` / `+Inf` / `NaN` log-weights → NaN | Reproduced and shown reachable from user-level inputs: a support-restricted target with `initial_params` outside the support, the default `randn` initialisation (6/4000 seeds at N=8, exactly the seeds whose initial cloud lies outside the support), and a target whose log density is NaN in a region (C3a–C3d) [N] |
| GI-F03 | scalar ABA Euler composition first order (1.000259 at 1,024 steps) | Confirmed through the package's own Strang dispatch on built-in geometries: pairwise order 0.99997 at 4,096 steps (D1) [N]; the z² defect proved [F] |

## GI-002A — Mathematical and implementation correspondence

Sources inspected: `README.md`, `docs/src/grammar.md`, `docs/src/execution.md`, all of `src/`. The accompanying paper (*Planning With Geometry*, alphaXiv 2611) was unreachable from this session. Paper correspondence is therefore **pending**; every contract below is the one stated by the package documentation and code.

**Contracts established.**

1. *Scaling.* Documentation: `α * G` with `α > 0`; for `ScaledGeometry(α, G)` the substep becomes `α·dt` (A2 trace: `A ⊕ 2B` executes `A(h/2) → B(2h) → A(h/2)`) [C]. The constructor tests `w > 0`, so `Inf`, `1e300` and `true` pass and `NaN`, `0`, `-1` are rejected (`A4_scaling_contract.tsv`) [N].
2. *Normalisation.* Documentation: `log wᵢ ← log wᵢ + Δt(log π − log ρ̂)`, then subtract logsumexp. Executed Fisher–Rao update equals this formula exactly (difference 0.0) [C]. The state contract (`ParticleState.logweights`, "normalized so logsumexp ≈ 0") has no defined value when every log-weight is `-Inf` or any is NaN/`+Inf`.
3. *Splitting.* Documentation: `Strang` is "symmetric second-order operator splitting"; `LieTrotter` first order. Executed sequences (A2): `Strang`: `A(h/2) → B(h) → A(h/2)`, and for three terms `A(h/2) → B(h/2) → C(h) → B(h/2) → A(h/2)`; `LieTrotter`: `A(h) → B(h) → C(h)`; every substep is `ForwardEuler`. The symmetric arrangement matches Strang splitting [C]; the substep integrator determines the overall order (GI-002B).
4. *ULA.* Executed step equals the documented formula with supplied noise (difference 0.0) [C].
5. *Bures–Wasserstein projection.* Documentation states `x ← x + Δt(b + S(x − μ̂))` and `Σ̂' = (I+ΔtS)Σ̂(I+ΔtS)ᵀ`. The executed update is `x ← μ̂ + Δμ + exp(Δt S)(x − μ̂)`, with eigenvalues of `ΔtS` clipped to ±0.5 and a Mahalanobis trust region of 2 on `Δμ`. Measured: executed vs. exponential form 2.2e-16; executed vs. documented affine form 7.5e-3 at dt = 0.05 (`A3_update_formulas.tsv`) [C]. Both forms are first-order consistent; the documentation describes a different map from the one executed.

**Dispatch coverage** (`A1_dispatch_coverage.tsv`). Of 23 documented or grammar-admitted compositions, 13 execute and 10 raise `MethodError` on the first step:

| Composition | Where documented |
|---|---|
| `(Newton()*FisherRao()) ↓ FullRankGaussian()` | grammar example 4 |
| `(Wasserstein() ⊕ 0.5*Stein(k)) ↓ GaussianMixture(5)` | grammar example 6 |
| `CovPreconditioner()*Wasserstein()` | grammar example 7, README table |
| `M*Wasserstein() ⊕ FisherRao() ⊕ Stein(k)` | grammar example 8 |
| `MatrixPreconditioner(M)*Wasserstein()` | grammar/README tables |
| `2.0*(Wasserstein() ⊕ FisherRao())` | scaling defined for any `G` |
| `Constrained(Wasserstein() ⊕ FisherRao(), c)` | constraints compose with geometries |
| `Stein(Matern32Kernel())` | `Stein(k::Kernel)`; execution docs list two supported kernels |
| explicit `integrator=Strang` on a non-sum; `ForwardEuler` on a sum | integrator table |

The grammar is described as a symbolic layer, and execution as dispatching to "a general solver … or a specialized solver". These cases have neither. This is a documentation/coverage gap; the assessment proposes no code for it (feature work belongs to the maintainers).

## GI-002B — Package-specific convergence

Errors on [0, 1], n = 2³ … 2¹²; fitted order over the last six levels; full tables in `results/B_*.tsv`.

**Deterministic** (no randomness enters).

| Scheme (path executed) | Order | Expected |
|---|---|---|
| D1 `Stein(k) ⊕ 0.5*Stein(k)`, default `Strang` (built-in) | 0.9998 | 1 |
| D1 same, `LieTrotter` | 0.9998 | 1 |
| D1 `1.5*Stein(k)`, `ForwardEuler` | 0.9994 | 1 |
| D1 `(Newton()*Stein(k)) ⊕ Stein(k)`, `Strang` (built-in) | 1.0001 | 1 |
| D2 Strang dispatch, exact non-commuting subflows | 2.0000 | 2 |
| D2 Strang dispatch, Euler subflows | 1.0018 | 1 |
| D2 Strang dispatch, second-order subflows | 2.0035 | 2 |
| D2 LieTrotter dispatch, exact subflows | 0.9993 | 1 |
| D2 Strang dispatch, three terms / `A ⊕ 2B`, exact | 2.0000 / 2.0000 | 2 |
| D3 Heun on A+B, independent | 2.0044 | 2 |
| D3 Heun via package `ForwardEuler` | 2.0044 | 2 |

D1 rests on an exact premise checked to 1e-15: one particle under `Stein(k)` follows `x' = ∇log π(x)` (`k(x,x) = 1`, `∇k(x,x) = 0`), and under `Newton()*Stein(k)` follows `x' = −(x − m)` [C]. On a Gaussian target all D1 terms commute, so the splitting error is identically zero; the observed first order is entirely the forward-Euler substep error. D2 isolates the dispatch: with exact subflows the package's Strang arrangement is second order and Lie–Trotter first order, as splitting theory predicts [N]. Conclusion: **the package's Strang dispatch is a correct symmetric splitting; with the forward-Euler substeps it always uses, the composite scheme is first order.** The documented "second-order" property holds only for subflows solved to at least second order [N, F].

**Stochastic** (Langevin noise; 1-D target N(0, 1/λ), one particle).

The package's one-step map for each scheme equals an explicit linear Gaussian recursion, to 1e-14 relative, with the Gaussian draws supplied by a controlled RNG [C]. Errors are then computed in closed form against the exact Ornstein–Uhlenbeck solution:

| Scheme | Strong (RMS, pathwise) | Weak, mean | Weak, 2nd moment |
|---|---|---|---|
| ULA `Wasserstein()` | 1.0007 | 1.0008 | 1.0013 |
| `Stein(k) ⊕ Wasserstein()`, Strang | 1.0002 | 1.0004 | 0.9997 |
| `0.5*Wasserstein() ⊕ 0.5*Wasserstein()`, Strang (3 draws/step) | — | 1.0004 | 1.0006 |

Strong order 1 reflects additive noise (Euler–Maruyama coincides with Milstein). Monte Carlo through the package with coupled Brownian paths (M = 400, finest level 2¹²) gives strong orders 1.029 and 1.018, and every level agrees with the closed-form coarse-vs-fine expectation (|z| < 4, all 14 levels; `B_S_strong_MC.tsv`) [N]. The ULA invariant variance is 2/(λ(2−λh)), bias h/(2−λh): weak order one at stationarity (`B_ULA_invariant_bias.tsv`; Lean `ula_stationary_factor`) [F, N].

Distinctions kept: deterministic order is a property of the flow map; strong order compares paths driven by the same Brownian motion; weak order compares laws. The one-particle `Stein ⊕ Wasserstein` construction tests integrator convergence to its SDE (drift 2λ, invariant variance 1/(2λ)); it is a test construct, separate from the sampling correctness of SVGD with many particles.

## GI-002C — Numerical stability (reachable through the public API)

`results/C_stability.tsv`, `C5_*.tsv`. "Reachable" means constructed with `GradientFlow`, `GeometricSampler` and `AbstractMCMC.sample`/`step` on a `LogDensityProblems` target.

| ID | Construction | Observation | Class |
|---|---|---|---|
| C1a/b | `Inf * Wasserstein()`; `Wasserstein() ⊕ Inf * FisherRao()` | NaN particles; NaN log-weights, ESS NaN; no error | defect |
| C1c | finite `1e300 * Wasserstein()`, `dt = 1e10` | α·dt overflows, non-finite state | edge (finite inputs) |
| C2 | `dt` NaN or Inf | silent non-finite states for every geometry | defect |
| C2 | `dt < 0` | ULA: late `DomainError` from `sqrt`; Fisher–Rao: runs silently and moves away from π (discrete KL 0.675 → 1.794, vs 0.197 for dt > 0) | defect |
| C3a–d | log π = −Inf at every particle; NaN at one particle | all log-weights NaN; ESS NaN, so resampling never triggers; NaN persists after particles enter the support (absorbing) | defect (GI-F02) |
| C3e | same non-finite weights in the BW projection path | silently replaced by uniform weights | inconsistent contracts |
| C4a | uniform weights, N = 1…2000 | computed ESS < N by round-off for 932 values of N; systematic resampling of a uniform cloud preserves all particles in every such case | benign |
| C4c | Fisher–Rao, dt = 1e4 | ESS stays in [1, N], finite | stable |
| C5t | BW projection on N(0, 1/p), sweep dt·p | converges for dt·p ∈ {0.5, 0.9, 0.99}; for dt·p ≥ 1.01 the variance enters a 2-cycle (e.g. σ²p alternating 1.2072/0.8535 at 1.01; ratio e^{±1} once clipping engages); the mean fails for dt·p > 2 | reachable non-convergence |
| C5 | cond(P) = 1e4 at dt·λmax = 5 vs 0.5 | ‖Σ̂P − I‖ = 0.53 vs 2.0e-9 | same threshold |
| C5 | cond(P) = 1e16, dt·λmax = 5e6 | Σ̂ collapses to rank 1, then diverges (mean error 2.7e43 σ) | reachable divergence |
| C5 | d = 5, N = 4 | Σ̂ rank 3, ‖Σ̂P − I‖ = 1.0 with no warning; N = 6 converges (1e-14) | limitation: N ≥ d+1 |
| C5s | P = diag(1e4, 1), dt = 0.05 | mean in the stiff coordinate oscillates within ±2.4 σ indefinitely | bounded non-convergence |
| C6 | Strang `Stein ⊕ 0.5 Stein`, λh = 3.95 / 4.05 | bounded / explosive; boundary λh = 4 | explicit-Euler stability (expected) |

The BW thresholds follow from linearising the executed update about Σ̂ = P⁻¹: covariance amplification 1 − 2 dt·p (stable iff 0 < dt·p < 1), mean amplification 1 − dt·p (stable iff 0 < dt·p < 2) [F: `bw_linear_amp`, `euler_mean_amp`; N: C5t]. The clipping and trust region keep the iterates finite and positive definite (as the code comment states); convergence still requires dt·λmax(P) < 1. Above it, the output can look stationary while being wrong (C5t, C5s).

## GI-002D — Independent formal mathematics

`lean/GI002.lean`, 14 theorems, core Lean, `#print axioms` shows only `propext`, `Classical.choice`, `Quot.sound` (`results/D_lean_axioms.txt`), no `sorry` [F]:

| Theorem | Statement (ℤ) |
|---|---|
| `strangEuler_expand` | (2+αz)(1+βz)(2+αz) = 4 + 4(α+β)z + (α²+4αβ)z² + α²βz³ |
| `strangEuler_z2_defect` | (α²+4αβ) − 2(α+β)² = −(α²+2β²) |
| `strangEuler_defect_zero_iff`, `strangEuler_defect_neg` | defect = 0 ⇔ α = β = 0; strictly negative otherwise |
| `lieEuler_expand`, `lieEuler_z2_defect` | (1+αz)(1+βz) = 1+(α+β)z+αβz²; 2αβ − (α+β)² = −(α²+β²) |
| `strangRK2_expand` | Strang with second-order substeps matches 128·exp to z² (explicit z³ remainder) |
| `pow_sub_pow_eq`, `global_from_local` | aⁿ − bⁿ = (a−b)·Σaᵏbⁿ⁻¹⁻ᵏ; a local z² defect factors through n steps |
| `ula_stationary_factor`, `ula_bias_numerator` | 1−(1−λh)² = λh(2−λh); 2 − (2−λh) = λh |
| `bw_linear_amp`, `euler_mean_amp` | \|b−2a\| < b ⇔ 0 < a < b; \|b−a\| < b ⇔ 0 < a < 2b |
| `strangEuler_boundary` | (2−4)³ = −2³ (C6 boundary) |

**RLT kernel registrations** (`rlt/`, `results/D_rlt_registrations.tsv`): closed ground instances, generated by the untrusted `rlt gen` and accepted by the RLT kernel under PEANO-ARITH with Γ = ∅ [F]:

| ID | Instance of | Instance | Steps | Verdict |
|---|---|---|---|---|
| GI002.R1 | `strangEuler_expand` | α=2, β=1, z=3 (both sides 256) | 3241 | ACCEPT |
| GI002.R2 | `strangEuler_z2_defect` (ℕ form x + d = y) | α=2, β=1 | 329 | ACCEPT |
| GI002.R3 | `lieEuler_z2_defect` (ℕ form) | α=3, β=2 | 341 | ACCEPT |
| GI002.R4 | `strangRK2_expand` | α=β=z=1 (845) | — | not registered: 7,010,238 term nodes exceed RLT's 1,000,000 limit (`results/D_rlt_R4_resource_limit.txt`) |

Each RLT result establishes its closed equation only; the universally quantified statements are Lean results. Neither kernel checks Julia. The chain from formal statement to package behaviour is: [F] polynomial → [C] executed one-step map equals that polynomial (D1 scalar test; S one-step tests; C5t threshold) → [N] observed order or threshold.

## GI-002E — Upstream contribution (proposal, separate branch)

Branch `rlt-gi-002-upstream-proposal`, one commit on the pin (`proposed/0001-rlt-gi-002-proposed-corrections.patch`). Existing tests unchanged.

| Change | Defect addressed | Evidence |
|---|---|---|
| `ScaledGeometry`: weight must be finite and positive | GI-F01, C1a/b | regression tests |
| `GeometricSampler`: integrator `dt` must be finite and positive | C2 | regression tests |
| `_normalize_logweights!`: `DomainError` naming the cause when logsumexp is non-finite | GI-F02, C3 | regression tests incl. two `sample` reproductions |
| `docs/src/execution.md`: Strang with Euler substeps is first order; BW update documented as executed, with its dt·λmax(P) < 1 condition | A3, D1/D2, C5t | — |
| `test/regression_tests.jl` (26 assertions) | splitting sequence and observed first order pinned as tests | — |

Results: proposal branch `Pkg.test` 94/94 (68 original + 26 new). The same regression file at the unmodified pin: 10 pass, 16 fail, the failures being exactly the defect assertions (`results/E_regressions_at_pin.log`).

Maintainer decisions flagged, deliberately left open: whether a non-finite logsumexp should raise (proposed) or map to a limiting point mass for `+Inf`; whether `dt` validation belongs in `GeometricSampler` (proposed) or the integrator types; how to close the dispatch-coverage gap (GI-002A); whether to make the BW step size adaptive. The Strang order is addressed in documentation; a second-order Strang would need second-order subflow integrators, including for the stochastic terms.

## GI-002F — Reproducibility

`replay.sh [RLT_CHECKOUT]` re-runs everything from a clone: pins, `MANIFEST.sha256`, baseline at the pin in a clean worktree, scripts A/B/C/E, comparison of fresh against committed results (`scripts/compare_results.jl`), the proposal branch test, Lean with axiom audit, and RLT registrations. Absent tools are reported SKIPPED. `EVIDENCE.tsv` maps each claim to its files and evidence class. `results/environment.txt` records versions.

## Attribution

Cite per the RLT FRO attribution policy (rlt-fro.now/attribution/) as RLT-GI-002, with the source pin above. The work keeps formal results, implementation correspondence, numerical evidence and proposed changes distinct. AI assistance: the scripts, proofs, analysis and this document were produced with Claude (Anthropic) under the direction of RLT FRO; independent replay and review are pending.
