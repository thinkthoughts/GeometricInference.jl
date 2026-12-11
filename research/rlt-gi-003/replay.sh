#!/usr/bin/env bash
# RLT-GI-003 — reproducible replay.
# Usage: research/rlt-gi-003/replay.sh [RLT_CHECKOUT]
# Requires Julia 1.13.3; optional: Lean (v4.34.0-rc2), Node, an RLT checkout at
# 6514e29a59e2805b7feded176763318afe05b1d5. Absent tools → SKIPPED, never PASS.
# Committed raw values were produced with OPENBLAS_CORETYPE=Haswell; the replay
# fixes that kernel explicitly (A1 records every other kernel).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
PIN=0cc585c02901127158d99c9e9a4d58e6975963c8; PRED=7281ee51a924ecfdb1ccdd94054532501dc9fe51; PREREG=8932ec1
export OPENBLAS_CORETYPE=Haswell
RLT_CHECKOUT="${1:-}"; WORK="$(mktemp -d)"; FRESH="$WORK/results"; mkdir -p "$FRESH"
declare -a REPORT; fail=0
step() { REPORT+=("$(printf '%-52s %s' "$1" "$2")"); [[ "$2" == FAIL* ]] && fail=1; echo "== $1: $2"; }
cd "$HERE"

# 0. pins and preservation
[[ "$(julia --version | awk '{print $3}')" == 1.13.3 ]] && step "julia 1.13.3" PASS || step "julia 1.13.3" FAIL
git -C "$REPO" merge-base --is-ancestor "$PRED" HEAD && step "predecessor 7281ee5 is ancestor" PASS || step "predecessor 7281ee5 is ancestor" FAIL
git -C "$REPO" diff --quiet "$PIN" HEAD -- src test docs ext Project.toml && step "upstream files unchanged vs pin" PASS || step "upstream files unchanged vs pin" FAIL
git -C "$REPO" diff --quiet "$PRED" HEAD -- research/rlt-gi-002 && step "RLT-GI-002 evidence unchanged vs 7281ee5" PASS || step "RLT-GI-002 evidence unchanged vs 7281ee5" FAIL
git -C "$REPO" diff --quiet "$PREREG" HEAD -- research/rlt-gi-003/criteria/CRITERIA.md research/rlt-gi-003/criteria/classify.jl research/rlt-gi-003/criteria/compare_v2.jl research/rlt-gi-003/criteria/classification.tsv \
  && step "pre-registered criteria unchanged since 8932ec1" PASS || step "pre-registered criteria unchanged since 8932ec1" FAIL
sha256sum -c --quiet MANIFEST.sha256 && step "MANIFEST.sha256" PASS || step "MANIFEST.sha256" FAIL
julia --project=. -e 'using Pkg; Pkg.instantiate()' > "$WORK/inst.log" 2>&1

# 1. classification re-derived from definitions
cp criteria/classification.tsv "$WORK/classification.committed.tsv"
julia --project=. criteria/classify.jl > "$FRESH/classify.log" 2>&1 \
  && cmp -s criteria/classification.tsv "$WORK/classification.committed.tsv" && step "classification re-derived identically" PASS || step "classification re-derived identically" FAIL
cp "$WORK/classification.committed.tsv" criteria/classification.tsv

# 2. attribution, dynamics, seeds (fresh outputs compared with committed ones)
if grep -q avx512f /proc/cpuinfo; then
  GI003_OUT="$FRESH" GI003_TRAJ="$WORK/traj" bash -c 'mkdir -p "$GI003_TRAJ"; scripts/gi003a_attribution.sh' > "$FRESH/attrib.log" 2>&1
  ok=1; for f in A1_perturbation_matrix.tsv A2_op_attribution_cond4.tsv A2_op_attribution_cond16.tsv; do cmp -s "$FRESH/$f" "results/$f" || ok=0; done
  [[ $ok == 1 ]] && step "attribution (A1, A2) identical" PASS || step "attribution (A1, A2) identical" "FAIL (host-dependent? see $FRESH)"
else
  step "attribution (A1, A2)" "SKIPPED (host lacks AVX-512; SkylakeX kernel unavailable)"
fi
GI003_OUT="$FRESH" julia --project=. scripts/gi003b_dynamics.jl > "$FRESH/dyn.log" 2>&1 && step "gi003b_dynamics.jl" PASS || step "gi003b_dynamics.jl" FAIL
GI003_OUT="$FRESH" julia --project=. scripts/gi003c_seeds.jl > "$FRESH/seeds.log" 2>&1 && step "gi003c_seeds.jl" PASS || step "gi003c_seeds.jl" FAIL
ok=1; for f in B1_reduced_vs_package.tsv B2_sensitivity.tsv B3_local_multipliers.tsv B4_scalar_basin_scan.tsv B4_flip_bifurcation.tsv B4_2d_random_starts.tsv B4_cond16_mechanism.tsv C1_seed_ensemble.tsv; do cmp -s "$FRESH/$f" "results/$f" || { ok=0; echo "differs: $f"; }; done
[[ $ok == 1 ]] && step "dynamics and seed results identical" PASS || step "dynamics and seed results identical" FAIL

# 3. criteria application
julia scripts/gi003e_corruption.jl ../rlt-gi-002/results "$FRESH/E2_corruption_suite.tsv" results/A3_gi002_under_skylakex results/A3_gi002_under_Sandybridge results/A3_gi002_under_Nehalem results/A3_gi002_under_Prescott results/A3_gi002_under_auto > "$FRESH/E2.log" 2>&1 \
  && cmp -s "$FRESH/E2_corruption_suite.tsv" results/E_criteria/E2_corruption_suite.tsv && step "corruption suite + 5 variants as expected" PASS || step "corruption suite + 5 variants as expected" FAIL
julia scripts/gi003e_vps.jl > "$FRESH/E3.log" 2>&1 && grep -c PASS_INVARIANT results/E_criteria/E3_vps_reported.tsv | grep -q 3 && step "VPS-reported values (3 PASS_INVARIANT)" PASS || step "VPS-reported values" FAIL

# 4. regression tests
julia --project=. scripts/test_gi003.jl > "$FRESH/tests.log" 2>&1 && step "test_gi003.jl ($(grep -oE 'RLT-GI-003\s+\|\s+[0-9]+' "$FRESH/tests.log" | awk '{print $3}') pass)" PASS || step "test_gi003.jl" FAIL

# 5. Lean
if command -v lean >/dev/null 2>&1; then
  ( cd "$WORK" && cp "$HERE/lean/GI003.lean" "$HERE/lean/GI003Audit.lean" "$HERE/lean/lean-toolchain" . && lean -o GI003.olean GI003.lean > lean.log 2>&1 \
    && LEAN_PATH=.:$(lean --print-libdir) lean GI003Audit.lean > "$FRESH/D_lean_axioms.txt" 2>&1 && cmp -s "$FRESH/D_lean_axioms.txt" "$HERE/results/D_lean_axioms.txt" ) \
    && step "Lean GI003 (11 theorems, axiom audit)" PASS || step "Lean GI003" FAIL
else step "Lean GI003" "SKIPPED (lean not on PATH)"; fi

# 6. RLT
if [[ -n "$RLT_CHECKOUT" ]]; then
  rlt/check.sh "$RLT_CHECKOUT" > "$FRESH/D_rlt_registrations.tsv" 2>/dev/null && cmp -s "$FRESH/D_rlt_registrations.tsv" results/D_rlt_registrations.tsv \
    && step "RLT GI003.R5–R7 ACCEPT, hashes match" PASS || step "RLT GI003.R5–R7" FAIL
  git -C "$REPO" checkout -q -- research/rlt-gi-003/rlt/proofs
else step "RLT GI003.R5–R7" "SKIPPED (no RLT_CHECKOUT)"; fi

# 7. VIS-002 JavaScript reference
if command -v node >/dev/null 2>&1; then
  node reference/test_bw_reference.js > "$FRESH/js.log" 2>&1 && step "VIS-002 JS reference vs Julia vectors" PASS || step "VIS-002 JS reference" FAIL
else step "VIS-002 JS reference" "SKIPPED (node not on PATH)"; fi

echo; echo "RLT-GI-003 replay summary (fresh outputs in $FRESH)"; printf '%s\n' "${REPORT[@]}"; exit $fail
