# RLT-GI-002 independent VPS replay — record (preserved)

Recorded in RLT-GI-003 as reported by the user on 2026-12-11. The RLT-GI-002
evidence (`research/rlt-gi-002/`, commit `7281ee51a924ecfdb1ccdd94054532501dc9fe51`)
is unchanged: its files, its comparator (`scripts/compare_results.jl`), its
replay script and its verdicts stand as committed. RLT-GI-003 adds an
explanation and a second, class-aware comparator; it relabels nothing.

| Gate | VPS outcome (as reported) |
|---|---|
| Replay gates | 12 of 13 passed |
| Original tests | 68/68 |
| Proposed corrections | 94/94 |
| Lean | 14 theorems, axiom audit passed |
| RLT | 3 registrations accepted, identical proof hashes |
| Numerical comparison (RLT-GI-002 rule) | **FAIL**: 29/31 result files agree; two Bures–Wasserstein files differ |

Reported values:

| Case | Metric | Original | VPS |
|---|---|---:|---:|
| cond 1e4, dt·λmax = 5 | mean error | 0.2902021237 | 1.124650425 |
| cond 1e4, dt·λmax = 5 | covariance error | agreed | agreed |
| cond 1e16, dt·λmax = 5e6 | mean error | 2.689342597e43 | 5.629508645e15 |
| cond 1e16, dt·λmax = 5e6 | covariance error | 4.316467287e100 | 4.352736011e28 |
| cond 1e16, dt·λmax = 5e6 | covariance rank | 1 | 1 |

VPS evidence location: `~/rlt-gi-002-vps-evidence/` on the VPS, with a verified
SHA-256 manifest. Its contents are not yet in this repository; the values
above are as stated in the user's message (`criteria/vps_reported.tsv`).
