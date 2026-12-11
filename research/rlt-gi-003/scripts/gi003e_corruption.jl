# RLT-GI-003E — test the pre-registered comparator against deliberately
# corrupted RLT-GI-002 results. Each case copies the committed results,
# applies one corruption, runs compare_v2, and checks the verdict against the
# expectation written here before the run. Cases marked "limit" document the
# detection limits stated in CRITERIA.md §7 (accepted by design).
# Usage: julia corruption.jl COMMITTED_DIR OUT_TSV [VARIANT_DIR ...]

include(joinpath(@__DIR__, "..", "criteria", "compare_v2.jl"))
using Printf

committed = ARGS[1]; out = ARGS[2]; variants = ARGS[3:end]

function with_copy(f)
    d = mktempdir()
    for x in readdir(committed)
        cp(joinpath(committed, x), joinpath(d, x))
    end
    f(d)
    return d
end
function edit_cell!(dir, file, line, col, newval)
    p = joinpath(dir, file)
    L = readlines(p)
    F = split(L[line], '\t')
    F[col] = newval
    L[line] = join(F, '\t')
    write(p, join(L, '\n') * "\n")
end
cell(dir, file, line, col) = split(readlines(joinpath(dir, file))[line], '\t')[col]
scale(s, f) = @sprintf("%.9e", parse(Float64, s) * f)

# (id, description, expected verdict, expected FAIL location or "", mutation)
cases = [
    ("K01", "B_summary fitted order 0.9998 → 1.9998", false, "B_summary.tsv", d -> edit_cell!(d, "B_summary.tsv", 2, 3, "1.999800")),
    ("K02", "DETERMINED error ×(1+1e-5)", false, "B_D2_strang_exact.tsv", d -> edit_cell!(d, "B_D2_strang_exact.tsv", 5, 3, scale(cell(d, "B_D2_strang_exact.tsv", 5, 3), 1 + 1e-5))),
    ("K03", "near-zero DETERMINED 0 → 1e-10 (A3 ULA)", false, "A3_update_formulas.tsv", d -> edit_cell!(d, "A3_update_formulas.tsv", 2, 2, "1.000000000e-10")),
    ("K04", "CHAOTIC cond4 mean 0.290 → 2.5 (bound 2.4754)", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 3, 5, "2.500000000e+00")),
    ("K05", "CHAOTIC cond4 mean → NaN", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 3, 5, "NaN")),
    ("K06", "CHAOTIC cond4 mean → negative", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 3, 5, "-2.902021237e-01")),
    ("K07", "DETERMINED cond4 cov ×(1+1e-5)", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 3, 6, scale(cell(d, "C5_bw_conditioning.tsv", 3, 6), 1 + 1e-5))),
    ("K08", "DIVERGENT cond16 mean → 9.0e6 (threshold 9.186e6)", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 6, 5, "9.000000000e+06")),
    ("K09", "DIVERGENT cond16 rank 1 → 2", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 6, 7, "2")),
    ("K10", "DIVERGENT cond16 cov → 1e10 (threshold 1.083e11)", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 6, 6, "1.000000000e+10")),
    ("K11", "CHAOTIC x=2.1 mean → 2.7 (bound 2.6524)", false, "C5_bw_stability_threshold.tsv", d -> edit_cell!(d, "C5_bw_stability_threshold.tsv", 9, 3, "2.700000000e+00")),
    ("K12", "2-cycle values x=1.5 first entry +1e-4", false, "C5_bw_stability_threshold.tsv", d -> edit_cell!(d, "C5_bw_stability_threshold.tsv", 7, 4, "1.508201,0.554799,1.508101,0.554799")),
    ("K13", "near-zero DETERMINED x=0.9 mean 1.4e-17 → 1e-9", false, "C5_bw_stability_threshold.tsv", d -> edit_cell!(d, "C5_bw_stability_threshold.tsv", 3, 3, "1.000000000e-09")),
    ("K14", "stiff-mean trajectory step 100 +1e-3", false, "C5_stiff_mean_trajectory.tsv", d -> edit_cell!(d, "C5_stiff_mean_trajectory.tsv", 101, 2, scale(cell(d, "C5_stiff_mean_trajectory.tsv", 101, 2), 1 + 1e-3))),
    ("K15", "C_stability text classification changed", false, "C_stability.tsv", d -> edit_cell!(d, "C_stability.tsv", 2, 4, "stable")),
    ("K16", "A1 dispatch outcome MethodError → OK", false, "A1_dispatch_coverage.tsv", d -> edit_cell!(d, "A1_dispatch_coverage.tsv", 5, 3, "OK")),
    ("K17", "file deleted (B_summary.tsv)", false, "B_summary.tsv", d -> rm(joinpath(d, "B_summary.tsv"))),
    ("K18", "row deleted (B_D1_strang_stein_halfstein.tsv)", false, "B_D1_strang_stein_halfstein.tsv", d -> (p = joinpath(d, "B_D1_strang_stein_halfstein.tsv"); L = readlines(p); write(p, join(L[1:end-1], '\n') * "\n"))),
    ("K19", "DETERMINED_BY_ENSEMBLE d=5,N=4 mean ×(1+1e-4)", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 7, 5, scale(cell(d, "C5_bw_conditioning.tsv", 7, 5), 1 + 1e-4))),
    ("K20", "DETERMINED cond8 (dt·λmax=500) mean ×(1+1e-4)", false, "C5_bw_conditioning.tsv", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 5, 5, scale(cell(d, "C5_bw_conditioning.tsv", 5, 5), 1 + 1e-4))),
    ("K21", "two corruptions: K04 + K07", false, "C5_bw_conditioning.tsv", d -> (edit_cell!(d, "C5_bw_conditioning.tsv", 3, 5, "3.0"); edit_cell!(d, "C5_bw_conditioning.tsv", 3, 6, "0.6"))),
    # detection limits (CRITERIA §7): accepted by design
    ("L01", "limit: CHAOTIC cond4 mean → 2.47 (inside bound)", true, "", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 3, 5, "2.470000000e+00")),
    ("L02", "limit: DETERMINED error ×(1+1e-7) (below rtol)", true, "", d -> edit_cell!(d, "B_D2_strang_exact.tsv", 5, 3, scale(cell(d, "B_D2_strang_exact.tsv", 5, 3), 1 + 1e-7))),
    ("L03", "limit: DIVERGENT cond16 mean → 1e20", true, "", d -> edit_cell!(d, "C5_bw_conditioning.tsv", 6, 5, "1.000000000e+20")),
]

rows = Any[]
allok = true
for (id, desc, expect_ok, where_, mut) in cases
    d = with_copy(mut)
    rep = compare_dirs(committed, d)
    ok = all(r -> !(r[4] in ("FAIL", "MISSING")), rep)
    fails = unique([r[1] for r in rep if r[4] in ("FAIL", "MISSING")])
    located = expect_ok || (where_ in fails && length(fails) == 1)
    match = (ok == expect_ok) && located
    global allok &= match
    push!(rows, (id, desc, expect_ok ? "REPRODUCES" : "DOES_NOT_REPRODUCE", ok ? "REPRODUCES" : "DOES_NOT_REPRODUCE", join(fails, ","), match ? "as expected" : "UNEXPECTED"))
    @printf("%-4s %-52s expected %-18s observed %-18s %s\n", id, desc, rows[end][3], rows[end][4], rows[end][6])
    rm(d; recursive=true)
end
for v in variants
    rep = compare_dirs(committed, v)
    ok = all(r -> !(r[4] in ("FAIL", "MISSING")), rep)
    npi = count(r -> r[4] == "PASS_INVARIANT", rep)
    global allok &= ok
    push!(rows, ("V:" * basename(v), "environment variant (accepted)", "REPRODUCES", ok ? "REPRODUCES" : "DOES_NOT_REPRODUCE",
                 join(unique([r[1] for r in rep if r[4] == "FAIL"]), ","), ok ? "as expected ($npi PASS_INVARIANT)" : "UNEXPECTED"))
    @printf("%-28s observed %s\n", basename(v), rows[end][4])
end
open(out, "w") do io
    println(io, "id\tcase\texpected\tobserved\tfailing_files\toutcome")
    foreach(r -> println(io, join(r, '\t')), rows)
end
println(allok ? "ALL CASES AS EXPECTED" : "SOME CASES UNEXPECTED")
exit(allok ? 0 : 1)
