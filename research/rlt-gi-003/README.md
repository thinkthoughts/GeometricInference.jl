# RLT-GI-003 — cross-environment numerical reproducibility

Start with [`ASSESSMENT.md`](ASSESSMENT.md). [`EVIDENCE.tsv`](EVIDENCE.tsv) is the evidence register.
The RLT-GI-002 evidence in `../rlt-gi-002/` is unchanged; its failed VPS comparison is recorded in
`results/F0_gi002_vps_replay_record.md`.

| Path | Contents |
|---|---|
| `scripts/run_case.jl`, `traj_diff.jl`, `op_attrib.jl`, `gi003a_attribution.sh` | source attribution (kernels, CPU target, threads, ULP perturbations) |
| `scripts/gi003b_dynamics.jl` | reduced model vs package, precision ladder, local multipliers, global scans |
| `scripts/gi003c_seeds.jl` | initial-condition ensemble |
| `criteria/` | pre-registered criteria (`CRITERIA.md`), `classify.jl`, `classification.tsv`, `compare_v2.jl`, VPS-reported values |
| `scripts/gi003e_corruption.jl`, `gi003e_vps.jl` | corrupted-result suite, accepted variants, VPS evaluation |
| `scripts/test_gi003.jl` | regression tests |
| `lean/`, `rlt/` | formal extensions |
| `reference/` | VIS-002 reference model (Julia, JavaScript, test vectors, `REFERENCE.md`) |
| `replay.sh` | full replay; `MANIFEST.sha256` pins every input |

Replay: `research/rlt-gi-003/replay.sh /path/to/rlt` (RLT at `6514e29a59e2805b7feded176763318afe05b1d5`).
