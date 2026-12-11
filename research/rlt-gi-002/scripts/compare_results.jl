# RLT-GI-002F — compare freshly replayed results with the committed results.
# Usage: julia compare_results.jl COMMITTED_DIR FRESH_DIR
# Numeric fields: rtol 1e-6 (atol 1e-12). Text fields: exact.
# Volatile cells (documented chaotic regimes, where last-bit differences in
# BLAS/libm across machines are amplified) are compared by regime only:
#   * any |value| > 1e20 must be > 1e20 in both (divergence reproduced);
#   * C5_stiff_mean_trajectory.tsv: values must stay within ±3 σ units in both
#     (bounded non-convergent oscillation reproduced).

const VOLATILE_TRAJ = "C5_stiff_mean_trajectory.tsv"

function cmp_cell(a, b, file)
    a == b && return true
    x = tryparse(Float64, a); y = tryparse(Float64, b)
    (x === nothing || y === nothing) && return false
    file == VOLATILE_TRAJ && return abs(x) <= 3 && abs(y) <= 3
    (abs(x) > 1e20 || abs(y) > 1e20) && return abs(x) > 1e20 && abs(y) > 1e20
    isnan(x) && isnan(y) && return true
    return isapprox(x, y; rtol=1e-6, atol=1e-12)
end

function main(committed, fresh)
    bad = 0; checked = 0
    for f in sort(readdir(committed))
        endswith(f, ".tsv") || f == "A2_splitting_trace.txt" || continue
        f == "D_rlt_registrations.tsv" && continue   # compared by check.sh (proof hashes)
        p = joinpath(fresh, f)
        if !isfile(p)
            println("MISSING  $f"); bad += 1; continue
        end
        A = split.(readlines(joinpath(committed, f)), '\t')
        B = split.(readlines(p), '\t')
        ok = length(A) == length(B) && all(length(a) == length(b) && all(cmp_cell(x, y, f) for (x, y) in zip(a, b)) for (a, b) in zip(A, B))
        checked += 1
        if !ok
            bad += 1
            println("DIFF     $f")
            for (i, (a, b)) in enumerate(zip(A, B))
                a == b || println("   line $i\n     committed: ", join(a, " | "), "\n     fresh:     ", join(b, " | "))
            end
        else
            println("OK       $f")
        end
    end
    println("compared $checked result files, $bad differing")
    return bad == 0
end

exit(main(ARGS[1], ARGS[2]) ? 0 : 1)
