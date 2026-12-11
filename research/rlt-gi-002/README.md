# RLT-GI-002 — research evidence

Independent verification of GeometricInference.jl at `0cc585c02901127158d99c9e9a4d58e6975963c8`.
Start with [`ASSESSMENT.md`](ASSESSMENT.md); [`EVIDENCE.tsv`](EVIDENCE.tsv) maps each claim to its files.

| Path | Contents |
|---|---|
| `scripts/common.jl` | analytical targets, controlled RNG (coupled Brownian paths), independent test geometries |
| `scripts/gi002a_correspondence.jl` | GI-002A dispatch coverage, splitting trace, documented-formula checks, scaling contract |
| `scripts/gi002b_convergence.jl` | GI-002B deterministic, strong and weak convergence |
| `scripts/gi002c_stability.jl` | GI-002C reachable failure modes and BW stability threshold |
| `scripts/gi002e_regressions_at_pin.jl` | proposed regression tests run against the unmodified pin |
| `scripts/compare_results.jl` | fresh-vs-committed result comparison |
| `lean/` | GI-002D Lean proofs (core Lean, v4.34.0-rc2) and axiom audit |
| `rlt/` | GI-002D RLT kernel registrations (goals, generated proofs, `check.sh`) |
| `proposed/` | GI-002E proposal patch and regression tests (also on branch `rlt-gi-002-upstream-proposal`) |
| `results/` | committed outputs, logs, `environment.txt` |
| `replay.sh` | GI-002F full replay; `MANIFEST.sha256` pins every evidence input |

Replay: `research/rlt-gi-002/replay.sh /path/to/rlt` (RLT at `6514e29a59e2805b7feded176763318afe05b1d5`).
The package itself is unmodified on this branch.
