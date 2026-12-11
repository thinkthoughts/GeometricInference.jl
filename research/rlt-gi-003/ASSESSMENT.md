# RLT-GI-003 — Cross-Environment Numerical Reproducibility

| | |
|---|---|
| Repository | https://github.com/thinkthoughts/GeometricInference.jl |
| Upstream source pin | `0cc585c02901127158d99c9e9a4d58e6975963c8` (unchanged) |
| Research predecessor | `7281ee51a924ecfdb1ccdd94054532501dc9fe51` (RLT-GI-002, unchanged) |
| Branch | `rlt-gi-003` |
| Pre-registration commit | `8932ec1` — criteria, classification and comparator committed before any application |
| Host | Intel Xeon (Granite Rapids family; OpenBLAS auto-detects `Cooperlake`), 2 CPUs; Julia 1.13.3; OpenBLAS via libblastrampoline (ILP64) |
| Toolchains | Lean `v4.34.0-rc2` (core only); RLT `6514e29` (PEANO-ARITH); Node 22 |

Evidence classes, as in RLT-GI-002: **[F]** formal (Lean/RLT kernels, integer
statements), **[C]** implementation correspondence (executed code vs formula),
**[N]** numerical, **[R]** reported by the user (VPS evidence not yet in the
repository). The RLT-GI-002 evidence and its failed VPS comparison are
preserved unchanged (`results/F0_gi002_vps_replay_record.md`).

## Summary

The two differing Bures–Wasserstein files have one computational cause and
one mathematical cause.

* **Computational:** OpenBLAS selects architecture-specific kernels. This
  sandbox forces `OPENBLAS_CORETYPE=Haswell` through its environment, a
  setting that RLT-GI-002's `environment.txt` did not record. Running with
  `OPENBLAS_CORETYPE=SkylakeX`, or with the variable unset (auto-detection
  picks an AVX-512 kernel here), reproduces the VPS values exactly:
  1.1246504253320033, 5.62950864501257e15 and 4.352736010852233e28 [N]. Run
  under that kernel, the RLT-GI-002 comparator reports the same outcome as on
  the VPS, 2 of 31 files differing, and in the same two files [N].
* **Mathematical:** the differing cells are terminal mean errors in regimes
  where the executed map is chaotic (finite-time Lyapunov exponent 0.53–0.56
  per step at cond 1e4, 0.06 at x = 2.1, 0.44 at x = 3.0) or divergent
  (cond 1e16). A 1–5 ULP difference at step 1 reaches order one in about 60
  steps; the step-20000 value would need about 16,000 bits to determine
  [N, F]. The covariance errors agree because the covariance subsystem is
  autonomous and, on the clipped cycle, neutral (multiplier exactly 1) [N].

A class-aware comparison, pre-registered before application, accepts all
five OpenBLAS kernel variants. It detects 21 of 21 deliberate corruptions,
each in the right file, and accepts the 3 declared detection-limit cases. The
RLT-GI-002 rule rejects every one of the five kernel variants [N].

## 1. Sources of cross-environment sensitivity (objective 1)

**Controlled factors** (`results/A1_perturbation_matrix.tsv`; bit-exact
per-step trajectories compared by `scripts/traj_diff.jl`):

| Variant | First bit difference | ULPs at first | ≥1e-6σ | ≥0.1σ | cond-1e4 terminal mean |
|---|---|---|---|---|---|
| reference: `OPENBLAS_CORETYPE=Haswell` (sandbox default) | — | — | — | — | 0.2902021237 |
| SkylakeX | step 1 | 1 | 39 | 63 | **1.1246504253** (= VPS) |
| auto (`Cooperlake` here) | step 1 | 1 | 39 | 63 | 1.1246504253 |
| Sandybridge / Nehalem / Prescott | step 1 | 4 / 3 / 5 | 39–43 | 60–65 | 0.764 / 0.426 / 0.667 |
| Julia `--cpu-target=generic` | none | — | — | — | identical |
| BLAS threads 1 vs 2 | none | — | — | — | identical |
| one ULP in one initial particle | step 4 | 1 | 49 | 69 | 0.0766 |
| one ULP in dt | step 1 | 1 | 39 | 60 | 0.2914 |
| Float32 | step 1 | — | 1 | 29 | 1.009 (out of scope) |

For cond 1e16 the same pattern holds. Every kernel diverges, at magnitudes
from 5.6e15 to 9.0e46, and SkylakeX/auto gives exactly the VPS pair.

**Operation-level attribution** (`results/A2_op_attribution_*.tsv`). The
package's step is replayed operation by operation, and the replay equals the
package step bit for bit under every kernel. The first intermediate to change
is a BLAS reduction: under SkylakeX it is `μ = X*w` (gemv, a 50-term sum),
under Sandybridge/Nehalem/Prescott it is `Σ = Xc_w*Xc'` (gemm). Target scores
and Julia's `exp` are identical under all kernels; LAPACK `syevr` outputs
change only where their inputs changed. The source is therefore the
summation order inside OpenBLAS kernels, established by measurement [N].

**Mathematical amplification** (`results/B2_sensitivity.tsv`). The reduced
map, run at 256, 512 and 1024 bits from the exact initial particles: 256 vs
512 bits separate (> 0.1σ) at step 329, 512 vs 1024 at step 644, so
λ ≈ 0.563 per step. The predicted Float64 horizon is 53·ln2/λ ≈ 65 steps; the
package separates from the 1024-bit reference at step 63 [N].

**Divergence mechanism at cond 1e16** (`results/B4_cond16_mechanism.tsv`). The
stiff target variance (1e-8) lies below the package's eigenvalue floor
ε_Σ = 1e-6. With the floor active and dt·λmax = 5e6, Σ̂ loses rank and grows
without bound. In the reference model with the floor set to 0, the same run
stays bounded (mean error 0.60, covariance error 1.0 after 4,000 steps). The
dt·λmax = 0.5 runs are inconclusive at 4,000 steps (the slow direction needs
of order 1e17 steps) [N].

## 2. Controlled perturbations (objective 2)

Covered: OpenBLAS kernels (5), Julia CPU target (2), BLAS threads (2), one-ULP
initial-condition and step-size perturbations, Float32, 20 random seeds
(`results/C1_seed_ensemble.tsv`), and step-size sweeps (B4, C5t of
RLT-GI-002). The seed ensemble shows the clipped 2-cycle ratio 2.718282 = e
for all 20 seeds, with cycle values that depend on the seed (lower value
0.44–0.80). Every terminal mean error lies inside its own envelope [N].

## 3. Local stability vs global convergence (objective 3)

**Reduced model** (`reference/BWReference.jl`). For a Gaussian target and
N ≥ d+1 particles, the executed update depends on the particles only through
(μ̂, Σ̂), and moves every particle by one affine map, with C = −Σ̂P and, when
the floor is inactive, S = Σ̂⁻¹ − P. It agrees with the package to ≤ 1.8e-15
relative in stable regimes over 50 steps, and to 1e-12 over 200 steps in the
regression tests [C].

**Local stability** at (m, P⁻¹). The clip and trust region are inactive near
the fixed point, and the linearisation decouples: mean multipliers 1 − dt·pᵢ,
covariance multipliers 1 − dt(pᵢ + pⱼ) in the eigenbasis of P. Locally stable
iff dt·λmax(P) < 1. The Jacobian computed by 256-bit central differences
matches the formula to ≤ 4.4e-16 in seven cases [C, N]; Lean
`local_stability_iff` proves the equivalence for the scaled integer form [F].

**Global behaviour** (numerical, not proved):

* Scalar covariance map u' = u·exp(2·clamp(x(1/u − 1), ±½)). For
  x ∈ {0.1 … 0.999} all 241 starts on [1e-6, 1e6] converge. At x = 1 the map
  undergoes a flip bifurcation, with 2-cycle amplitude ≈ 1.70·√(x − 1) just
  above (1.0001). For larger x the clipped cycle is a neutral family with
  ratio e [N].
* 2-D, random SPD starts with horizons scaled to the slowest mode:
  dt·λmax = 0.944 → 200/200 converge; 0.990 (cond 1e4, 303,031 steps) →
  20/20; 1.18 → 0/200; 1.01 → 0/20 [N].
* Where global behaviour departs: the ε_Σ floor (cond 1e16) and N ≤ d (Σ̂
  singular; outside the reference-model domain).

**Invariant envelope** for the mean (Lean `capped_step_invariant`,
`trajectory_bound`, `stays_inside`, `mahalanobis_component_bound`) [F]: for
diagonal P, |eᵢ'| ≤ max(|eᵢ|, 2√Σ_reg,ii) at every step. The package
trajectory satisfies it at all 6,000 coordinate-steps checked (3,000 steps in
the chaotic regime) [C].

## 4. Reproducibility criteria (objective 4)

`criteria/CRITERIA.md`, committed in `8932ec1` before application. Each
numeric cell of the RLT-GI-002 Bures–Wasserstein files is classified from the
experiment definition alone, using a 256/512-bit precision ladder:

| Class | Cells | Rule |
|---|---|---|
| DETERMINED | all remaining BW cells + all other files | rtol 1e-6, atol 1e-12 (predicted Float64 sensitivity κ ≤ 1e-7) |
| DETERMINED_BY_ENSEMBLE | d=5, N=4 (2 cells) | same; reference domain excluded, 1-ULP package ensemble spread ≤ 3.4e-13 |
| CHAOTIC_BOUNDED | cond-1e4 mean; x=2.1 mean; x=3.0 mean | finite and in [0, B]; B = 2.4754, 2.6524, 2.2482 (= 2√u_cycle,max) |
| DIVERGENT | cond-1e16 mean and covariance | ≥ 1e3 × step-0 metric (9.19e6; 1.08e11), rank exact |

The classification marks exactly the cells that differ across kernels. It
was produced without reading any result file. The RLT-GI-002 ad-hoc
exemptions (|value| > 1e20; ±3 on the stiff-mean trajectory) are withdrawn.
That trajectory is DETERMINED and passes the strict rule under every kernel.

## 5. Corrupted-result tests (objective 5)

`results/E_criteria/E2_corruption_suite.tsv`. Expected verdicts were written
into `scripts/gi003e_corruption.jl` before it ran; the thresholds are those
of the pre-registration commit.

* 21 corruptions are detected, each localized to the corrupted file. They
  cover all classes: fitted order, relative 1e-5 errors, near-zero atol
  cells, a chaotic value just outside its bound (2.5 vs 2.4754), NaN, a
  negative value, a divergent value just below its threshold, rank 1→2, the
  2-cycle list +1e-4, a trajectory step, text and dispatch outcomes, a
  deleted file, a deleted row, and a double corruption.
* 3 declared limit cases are accepted by design: a chaotic value inside its
  bound, a 1e-7 relative change, a divergent value of 1e20.
* 5 environment variants (SkylakeX, Sandybridge, Nehalem, Prescott, auto) →
  REPRODUCES. The RLT-GI-002 comparator reports "2 differing" for every one.
* VPS-reported values (`results/E_criteria/E3_vps_reported.tsv`) [R]: all
  three PASS_INVARIANT. They also equal this study's SkylakeX run to all 10
  reported digits.

## 6. Formal extensions (objective 6)

`lean/GI003.lean`, 11 audited theorems (plus one helper lemma) in core Lean, axioms propext / Classical.choice
/ Quot.sound only (`results/D_lean_axioms.txt`) [F]. They cover: the capped
step (three forms), trajectory bound and stays-inside induction, the 2-D
Mahalanobis component identity and bound, mode stability, local-stability
equivalence, mean-mode range, and the doubling horizon.

RLT kernel registrations under PEANO-ARITH (`results/D_rlt_registrations.tsv`)
[F]: GI003.R5 (Mahalanobis identity instance, 574 steps), R6 (multiplier
numerator instance, 26 steps), R7 (2⁸ = 256 doubling instance, 1,633 steps).
2⁹ exceeds the RLT term-node limit (`results/D_rlt_R7_n9_resource_limit.txt`),
as R4 did in RLT-GI-002. The RLT-GI-002 registrations R1–R3 re-check with
identical proof hashes.

## 7. VIS-002 reference model (objective 7)

`reference/` holds `BWReference.jl` (generic over number type),
`bw_reference.js` (dependency-free port), `vis002_vectors.json` (8 cases) and
`test_bw_reference.js`. Stable cases match the Julia reference at every step
(max |ΔΣ| ≤ 2.7e-15). Chaotic cases match for 20 steps and then only through
the covariance and the envelope. At x = 3.0 the terminal mean error is 1.42
in JS and 0.163 in Julia, both inside the envelope: the cross-environment
phenomenon, reproduced across languages. `REFERENCE.md` lists the regimes,
the facts each is backed by, and suggested controls.

## 8. Reproducibility package (objective 8)

`replay.sh [RLT_CHECKOUT]` checks the pins and verifies the pre-registered
files are unchanged since `8932ec1`. It then re-derives the classification
and reruns attribution, dynamics, the seed ensemble, the corruption and VPS
evaluations, the regression tests (6,816 assertions), Lean, RLT and the JS
reference. `EVIDENCE.tsv` is the evidence register; `MANIFEST.sha256` pins
every input.

## Findings for the record

1. RLT-GI-002's environment record omitted `OPENBLAS_CORETYPE`. That variable
   decides the BLAS kernels and, in chaotic regimes, the terminal values.
2. The RLT-GI-002 comparison treated terminal values from chaotic and
   divergent regimes as reproducible quantities. They are undetermined in
   Float64; their reproducible content is the invariant interval or the
   divergence.
3. The package behaviour itself is unchanged from RLT-GI-002's description:
   convergence requires dt·λmax(P) < 1. Below the floor ε_Σ the projected
   flow can diverge.

## Corrections made during the study

* B4 2-D scan: the first run used a fixed 20,000-step horizon and reported
  0/200 converged for cond 1e4 at dt·λmax = 0.99. The slow mode there has
  multiplier 1 − 9.9e-5, so the horizon was too short for a 1e-6 tolerance.
  Horizons are now scaled to the slowest local mode (30/(1 − ρ)); the scalar
  scan near x = 1 was corrected the same way. Commit `8932ec1` holds the
  first version of the script and its output.
* Classification development (before `8932ec1`): ladder separations were
  first rounded to Float64, hiding the 2⁻²⁵⁶ separation; the invariant bound
  was first taken from step 0 (20.1 for cond 1e4). Both were corrected before
  the pre-registration commit and before any application.

## Open items

* The VPS evidence directory (`~/rlt-gi-002-vps-evidence/`) is not yet in the
  repository; the VPS values here are as reported [R]. Its CPU model and
  `OPENBLAS_CORETYPE` setting (or the OpenBLAS core name) would confirm the
  kernel attribution directly.
* The classification constants (c = 64, κ ≤ 1e-7, divergence margin 10³) are
  pre-declared engineering margins, each with its justification in
  CRITERIA.md. The global-convergence statements in §3 are numerical.

## Attribution

Cite per the RLT FRO attribution policy (rlt-fro.now/attribution/) as
RLT-GI-003, with the pins above. AI assistance: scripts, proofs, analysis and
this document were produced with Claude (Anthropic) under the direction of
RLT FRO; independent replay and review are pending. No upstream pull request
was opened and the maintainer was not contacted.
