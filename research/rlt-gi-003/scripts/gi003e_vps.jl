# RLT-GI-003E — apply the pre-registered rules to the VPS-reported values, and
# compare them with this study's SkylakeX / auto-kernel reproduction.
include(joinpath(@__DIR__, "..", "criteria", "compare_v2.jl"))
using Printf
sky = joinpath(@__DIR__, "..", "results", "A3_gi002_under_skylakex", "C5_bw_conditioning.tsv")
L = Dict(split(l, '\t')[1] => split(l, '\t') for l in readlines(sky))
rows = Any[]
for l in readlines(joinpath(@__DIR__, "..", "criteria", "vps_reported.tsv"))
    startswith(l, "#") && continue
    f, r, m, orig, vps = split(l, '\t')
    v, why = judge(f, r, m, orig, vps)
    skyval = L[r][m == "mean_err" ? 5 : 6]
    agree = isapprox(parse(Float64, skyval), parse(Float64, vps); rtol=1e-9)
    push!(rows, (f, r, m, orig, vps, v, why, skyval, agree ? "equal to 10 significant digits" : "DIFFERENT"))
    @printf("%-28s %-8s VPS %-16s → %-15s | SkylakeX reproduction %s (%s)\n", r, m, vps, v, skyval, rows[end][end])
end
open(joinpath(@__DIR__, "..", "results", "E_criteria", "E3_vps_reported.tsv"), "w") do io
    println(io, "file\trow\tmetric\tcommitted_original\tvps_reported\tverdict_v2\tdetail\tthis_study_skylakex\tskylakex_vs_vps")
    foreach(r -> println(io, join(r, '\t')), rows)
end
