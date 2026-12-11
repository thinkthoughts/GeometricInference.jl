#!/usr/bin/env bash
# RLT-GI-003A — source attribution: run op_attrib.jl and run_case.jl under each
# OpenBLAS kernel, Julia CPU target and BLAS thread count; tabulate.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; cd "$HERE"
OUT="${GI003_OUT:-$HERE/results}"; TR="${GI003_TRAJ:-$(mktemp -d)}"; mkdir -p "$OUT"
KERNELS="Haswell SkylakeX Sandybridge Nehalem Prescott"
for case in cond4 cond16; do
  for ct in $KERNELS; do OPENBLAS_CORETYPE=$ct julia --project=. scripts/op_attrib.jl $case > "$TR/op_${case}_$ct.txt"; done
  { printf "operation\tkind"; for ct in $KERNELS; do printf "\t%s" $ct; done; echo
    paste $(for ct in $KERNELS; do echo "$TR/op_${case}_$ct.txt"; done) | grep -v '^#' | \
      awk -F'\t' '{printf "%s\t%s", $1, $2; for(i=3;i<=NF;i+=3) printf "\t%s", $i; print ""}'
    for ct in $KERNELS; do head -1 "$TR/op_${case}_$ct.txt"; done; } > "$OUT/A2_op_attribution_${case}.tsv"
done
{ echo -e "case\tvariant\tfirst_bit_diff_step\tulps_at_first\tfirst_step_ge_1e-6sd\tfirst_step_ge_0.1sd\tterminal_reference_Haswell\tterminal_variant"
for case in cond4_dt05 cond16; do
  sd=$([ $case = cond16 ] && echo 1e4 || echo 10)
  OPENBLAS_CORETYPE=Haswell julia --project=. scripts/run_case.jl $case "$TR/${case}_ref.tsv" > /dev/null
  run() { local v=$1; shift; "$@" > /dev/null
    r=$(julia scripts/traj_diff.jl "$TR/${case}_ref.tsv" "$TR/${case}_$v.tsv" $sd)
    echo -e "$case\t$v\t$(echo "$r" | cut -f1-6)"; }
  for ct in SkylakeX Sandybridge Nehalem Prescott; do run ct_$ct env OPENBLAS_CORETYPE=$ct julia --project=. scripts/run_case.jl $case "$TR/${case}_ct_$ct.tsv"; done
  run ct_auto env -u OPENBLAS_CORETYPE julia --project=. scripts/run_case.jl $case "$TR/${case}_ct_auto.tsv"
  run cpu_generic env OPENBLAS_CORETYPE=Haswell julia --project=. --cpu-target=generic scripts/run_case.jl $case "$TR/${case}_cpu_generic.tsv"
  for pt in blas1 blas2 ulp1 dtulp f32; do run p_$pt env OPENBLAS_CORETYPE=Haswell julia --project=. scripts/run_case.jl $case "$TR/${case}_p_$pt.tsv" $pt; done
done; } > "$OUT/A1_perturbation_matrix.tsv"
echo "auto-detected kernel on this host: $(env -u OPENBLAS_CORETYPE julia -e 'using LinearAlgebra; print(BLAS.lbt_get_config()); ccall((:openblas_get_corename64_, "libopenblas64_"), Cstring, ()) |> unsafe_string |> print' 2>&1)" > "$OUT/A0_host.txt"
lscpu | grep -E "Model name|Architecture" >> "$OUT/A0_host.txt"; env | grep -E '^OPENBLAS' | sort >> "$OUT/A0_host.txt"
