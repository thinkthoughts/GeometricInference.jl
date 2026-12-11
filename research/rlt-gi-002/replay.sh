#!/usr/bin/env bash
# RLT-GI-002F — reproducible replay of the independent assessment.
#
# Usage (from a clone of thinkthoughts/GeometricInference.jl on branch rlt-gi-002):
#   research/rlt-gi-002/replay.sh [RLT_CHECKOUT]
#
# Requirements: git, Julia 1.13.3 on PATH; optionally Lean 4 (elan, toolchain
# leanprover/lean4:v4.34.0-rc2) and an RLT checkout at
# 6514e29a59e2805b7feded176763318afe05b1d5 with a Rust toolchain.
# Steps that need an absent tool are reported SKIPPED, never PASSED.
#
# Exit 0 only if every step that ran passed.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PIN=0cc585c02901127158d99c9e9a4d58e6975963c8
JULIA_VERSION=1.13.3
RLT_CHECKOUT="${1:-}"
WORK="$(mktemp -d)"
FRESH="$WORK/results"
mkdir -p "$FRESH"
declare -a REPORT
fail=0
step() { REPORT+=("$(printf '%-44s %s' "$1" "$2")"); [[ "$2" == FAIL* ]] && fail=1; echo "== $1: $2"; }

# 0. Pins --------------------------------------------------------------------
v="$(julia --version | awk '{print $3}')"
[[ "$v" == "$JULIA_VERSION" ]] && step "julia version" "PASS ($v)" || step "julia version" "FAIL (found $v, need $JULIA_VERSION)"
git -C "$REPO" merge-base --is-ancestor "$PIN" HEAD && step "source pin is ancestor of HEAD" "PASS" || step "source pin is ancestor of HEAD" "FAIL"
if git -C "$REPO" diff --quiet "$PIN" HEAD -- src test docs Project.toml ext; then
  step "upstream files unchanged vs pin" "PASS (src test docs ext Project.toml)"
else
  step "upstream files unchanged vs pin" "FAIL"
fi
(cd "$HERE" && sha256sum -c --quiet MANIFEST.sha256) && step "evidence manifest (MANIFEST.sha256)" "PASS" || step "evidence manifest (MANIFEST.sha256)" "FAIL"

# 1. Upstream baseline at the pin, in a clean worktree -------------------------
git -C "$REPO" worktree add -q --detach "$WORK/pin" "$PIN"
if (cd "$WORK/pin" && julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()') > "$FRESH/baseline_pkg_test.log" 2>&1; then
  n="$(grep -oE 'GeometricInference.jl \|\s+[0-9]+\s+[0-9]+' "$FRESH/baseline_pkg_test.log" | awk '{print $3"/"$4}' | tail -1)"
  [[ "$n" == "68/68" ]] && step "GI-002 baseline Pkg.test at pin" "PASS ($n)" || step "GI-002 baseline Pkg.test at pin" "FAIL ($n)"
else
  step "GI-002 baseline Pkg.test at pin" "FAIL (see baseline_pkg_test.log)"
fi
git -C "$REPO" worktree remove --force "$WORK/pin"

# 2. Research scripts (GI-002A/B/C/E) ----------------------------------------
(cd "$HERE" && julia --project=. -e 'using Pkg; Pkg.instantiate()') > "$WORK/instantiate.log" 2>&1
for s in gi002a_correspondence gi002b_convergence gi002c_stability; do
  if (cd "$HERE" && GI002_OUT="$FRESH" julia --project=. "scripts/$s.jl") > "$FRESH/$s.log" 2>&1; then
    step "$s.jl" "PASS"
  else
    step "$s.jl" "FAIL (see $s.log)"
  fi
done
(cd "$HERE" && julia --project=. scripts/gi002e_regressions_at_pin.jl) > "$FRESH/E_regressions_at_pin.log" 2>&1
r="$(grep -E '^Regression ' "$FRESH/E_regressions_at_pin.log" | awk -F'|' '{print $2}' | awk '{print $1, $2, $3}')"
[[ "$r" == "10 16 26" ]] && step "regression tests at pin (defects detected)" "PASS (10 pass, 16 fail as expected)" || step "regression tests at pin (defects detected)" "FAIL ($r)"
julia "$HERE/scripts/compare_results.jl" "$HERE/results" "$FRESH" > "$FRESH/compare.log" 2>&1 \
  && step "fresh results match committed results" "PASS" || step "fresh results match committed results" "FAIL (see compare.log)"

# 3. Proposed upstream changes (separate branch) -----------------------------
if git -C "$REPO" rev-parse --verify -q rlt-gi-002-upstream-proposal >/dev/null || git -C "$REPO" rev-parse --verify -q origin/rlt-gi-002-upstream-proposal >/dev/null; then
  ref=rlt-gi-002-upstream-proposal; git -C "$REPO" rev-parse --verify -q $ref >/dev/null || ref=origin/rlt-gi-002-upstream-proposal
  git -C "$REPO" worktree add -q --detach "$WORK/prop" "$ref"
  (cd "$WORK/prop" && git diff "$PIN" -- src docs test | sha256sum | cut -d' ' -f1) > "$WORK/prop.diffsha"
  if (cd "$WORK/prop" && julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()') > "$FRESH/E_proposal_pkg_test.log" 2>&1; then
    n="$(grep -oE 'GeometricInference.jl \|\s+[0-9]+\s+[0-9]+' "$FRESH/E_proposal_pkg_test.log" | awk '{print $3"/"$4}' | tail -1)"
    [[ "$n" == "94/94" ]] && step "proposal branch Pkg.test" "PASS ($n: 68 original + 26 regression)" || step "proposal branch Pkg.test" "FAIL ($n)"
  else
    step "proposal branch Pkg.test" "FAIL"
  fi
  git -C "$REPO" worktree remove --force "$WORK/prop"
else
  step "proposal branch Pkg.test" "SKIPPED (branch rlt-gi-002-upstream-proposal absent)"
fi

# 4. Lean (GI-002D) ------------------------------------------------------------
if command -v lean >/dev/null 2>&1; then
  ( cd "$WORK" && cp "$HERE/lean/GI002.lean" "$HERE/lean/GI002Audit.lean" "$HERE/lean/lean-toolchain" . \
    && lean -o GI002.olean GI002.lean > lean.log 2>&1 \
    && LEAN_PATH=.:$(lean --print-libdir) lean GI002Audit.lean > "$FRESH/D_lean_axioms.txt" 2>&1 \
    && ! grep -q sorry GI002.lean && ! grep -q sorryAx "$FRESH/D_lean_axioms.txt" \
    && cmp -s "$FRESH/D_lean_axioms.txt" "$HERE/results/D_lean_axioms.txt" ) \
    && step "Lean GI002.lean (14 theorems, axiom audit)" "PASS" || step "Lean GI002.lean (14 theorems, axiom audit)" "FAIL"
else
  step "Lean GI002.lean" "SKIPPED (lean not on PATH)"
fi

# 5. RLT kernel registrations (GI-002D) ---------------------------------------
if [[ -n "$RLT_CHECKOUT" ]]; then
  if "$HERE/rlt/check.sh" "$RLT_CHECKOUT" > "$FRESH/D_rlt_registrations.tsv" 2>"$WORK/rlt.err" \
     && cmp -s "$FRESH/D_rlt_registrations.tsv" "$HERE/results/D_rlt_registrations.tsv"; then
    step "RLT kernel: GI002.R1–R3 (PEANO-ARITH)" "PASS (3 ACCEPT, proof hashes match)"
  else
    step "RLT kernel: GI002.R1–R3 (PEANO-ARITH)" "FAIL"
  fi
  git -C "$HERE" checkout -q -- rlt/proofs 2>/dev/null || true
else
  step "RLT kernel: GI002.R1–R3" "SKIPPED (no RLT_CHECKOUT argument)"
fi

echo
echo "RLT-GI-002 replay summary (fresh outputs in $FRESH)"
printf '%s\n' "${REPORT[@]}"
exit $fail
