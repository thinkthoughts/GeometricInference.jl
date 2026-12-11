#!/usr/bin/env bash
# RLT-GI-002D: generate (untrusted `rlt gen`) and kernel-check (`rlt check`)
# closed ground instances of the Lean identities under PEANO-ARITH.
# Usage: check.sh RLT_CHECKOUT   (RLT pinned at 6514e29a59e2805b7feded176763318afe05b1d5)
set -euo pipefail
RLT="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
PIN=6514e29a59e2805b7feded176763318afe05b1d5
test "$(git -C "$RLT" rev-parse HEAD)" = "$PIN" || { echo "RLT checkout is not at $PIN" >&2; exit 2; }
(cd "$RLT" && cargo build --release --quiet)
BIN="$RLT/target/release/rlt"
mkdir -p "$HERE/proofs" "$HERE/out"
status=0
while IFS=$'\t' read -r id thm inst goal; do
  [[ "$id" == \#* || -z "$id" ]] && continue
  f="$HERE/proofs/$id.rlt"
  (cd "$RLT" && "$BIN" gen "$goal" "$id") > "$f.new"
  if [[ -f "$f" ]] && ! cmp -s "$f" "$f.new"; then echo "MISMATCH: regenerated $id differs from committed proof" >&2; status=1; fi
  mv "$f.new" "$f"
  if (cd "$RLT" && "$BIN" check "$f") > "$HERE/out/$id.txt"; then v=ACCEPT; else v=REJECT; status=1; fi
  printf '%s\t%s\t%s\t%s\n' "$id" "$v" "$(sha256sum "$f" | cut -d' ' -f1)" "$thm"
done < "$HERE/goals.tsv"
exit $status
