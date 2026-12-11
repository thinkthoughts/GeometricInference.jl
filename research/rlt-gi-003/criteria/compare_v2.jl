# RLT-GI-003 — class-aware comparison of RLT-GI-002 result directories.
# Usage: julia compare_v2.jl COMMITTED_DIR FRESH_DIR [REPORT.tsv]
# Rules: criteria/CRITERIA.md. Exit 0 iff no FAIL and no MISSING.

const HERE = @__DIR__
const RTOL = 1e-6
const ATOL = 1e-12
const PRINT6_ATOL = 1e-6        # values printed with 6 decimals (sigma2p_last4)

# ---- classification -------------------------------------------------------
struct Cls
    class::String; init_mean::Float64; init_cov::Float64; bound::Float64
end
function load_classes()
    d = Dict{Tuple{String,String,String},Cls}()
    lines = readlines(joinpath(HERE, "classification.tsv"))
    for l in lines[2:end]
        f = split(l, '\t')
        d[(f[1], f[2], f[3])] = Cls(f[4], parse(Float64, f[8]), parse(Float64, f[9]), parse(Float64, f[10]))
    end
    return d
end
const CLS = load_classes()

# column → metric, per classified file; row key column = 1
const COLMAP = Dict(
    "C5_bw_conditioning.tsv" => Dict(5 => "mean_err", 6 => "cov_err"),
    "C5_bw_stability_threshold.tsv" => Dict(3 => "mean_err", 2 => "cov_err", 4 => "cov_err_list6"),
    "C5_stiff_mean_trajectory.tsv" => Dict(2 => "mean_err"),
)
rowkey(file, fields) = file == "C5_stiff_mean_trajectory.tsv" ? "all" : String(fields[1])

pf(s) = tryparse(Float64, s)
close_det(a, b) = (a == b) || (isnan(a) && isnan(b)) || isapprox(a, b; rtol=RTOL, atol=ATOL)

function judge(file, key, metric, a::AbstractString, b::AbstractString)
    if metric == "cov_err_list6"
        c = get(CLS, (file, key, "cov_err"), nothing)
        c === nothing && return ("FAIL", "no classification")
        c.class in ("DETERMINED", "DETERMINED_BY_ENSEMBLE") || return ("NOT_COMPARED", c.class)
        va = pf.(split(a, ',')); vb = pf.(split(b, ','))
        (any(isnothing, va) || any(isnothing, vb) || length(va) != length(vb)) && return ("FAIL", "unparsable list")
        ok = all(abs(x - y) <= PRINT6_ATOL for (x, y) in zip(va, vb))
        return ok ? ("PASS", "DETERMINED list, atol 1e-6 (6-decimal print)") : ("FAIL", "list differs beyond print precision")
    end
    c = get(CLS, (file, key, metric), nothing)
    c === nothing && return ("FAIL", "no classification for $key/$metric")
    x = pf(a); y = pf(b)
    (x === nothing || y === nothing) && return ("FAIL", "unparsable number")
    if c.class in ("DETERMINED", "DETERMINED_BY_ENSEMBLE")
        return close_det(x, y) ? ("PASS", c.class) : ("FAIL", "$(c.class): |Δ| beyond rtol 1e-6")
    elseif c.class == "CHAOTIC_BOUNDED"
        inb(v) = isfinite(v) && 0 <= v <= c.bound
        inb(x) || return ("FAIL", "committed value outside invariant [0, $(c.bound)]")
        inb(y) || return ("FAIL", "fresh value outside invariant [0, $(c.bound)]")
        return ("PASS_INVARIANT", "CHAOTIC_BOUNDED, both in [0, $(round(c.bound; sigdigits=6))]")
    elseif c.class == "DIVERGENT"
        thr = 1e3 * (metric == "mean_err" ? c.init_mean : c.init_cov)
        dv(v) = !isfinite(v) || v >= thr
        dv(x) || return ("FAIL", "committed value not divergent (< $thr)")
        dv(y) || return ("FAIL", "fresh value not divergent (< $thr)")
        return ("PASS_INVARIANT", "DIVERGENT, both ≥ 1e3 × step-0 ($(round(thr; sigdigits=4)))")
    else
        return ("NOT_COMPARED", c.class)
    end
end

function generic_cell(a, b)
    a == b && return true
    x = pf(a); y = pf(b)
    (x === nothing || y === nothing) && return false
    return close_det(x, y)
end

function compare_dirs(committed, fresh)
    report = Any[]
    for f in sort(readdir(committed))
        (endswith(f, ".tsv") || f == "A2_splitting_trace.txt") || continue
        f == "D_rlt_registrations.tsv" && continue
        p = joinpath(fresh, f)
        if !isfile(p)
            push!(report, (f, "-", "-", "MISSING", "file absent")); continue
        end
        A = split.(readlines(joinpath(committed, f)), '\t')
        B = split.(readlines(p), '\t')
        if length(A) != length(B)
            push!(report, (f, "-", "-", "FAIL", "row count $(length(A)) vs $(length(B))")); continue
        end
        cm = get(COLMAP, f, nothing)
        for (i, (a, b)) in enumerate(zip(A, B))
            if length(a) != length(b)
                push!(report, (f, string(i), "-", "FAIL", "column count")); continue
            end
            for (j, (x, y)) in enumerate(zip(a, b))
                if cm !== nothing && i > 1 && haskey(cm, j)
                    key = rowkey(f, a)
                    key != rowkey(f, b) && (push!(report, (f, string(i), string(j), "FAIL", "row key differs")); continue)
                    v, why = judge(f, key, cm[j], x, y)
                    push!(report, (f, string(i), string(j), v, why))
                else
                    generic_cell(x, y) || push!(report, (f, string(i), string(j), "FAIL", "GI-002 rule: '$x' vs '$y'"))
                end
            end
        end
    end
    return report
end

function summarize(report; io=stdout)
    counts = Dict{String,Int}()
    for r in report
        counts[r[4]] = get(counts, r[4], 0) + 1
    end
    for r in report
        r[4] in ("FAIL", "MISSING", "NOT_COMPARED", "PASS_INVARIANT") && println(io, join(r, '\t'))
    end
    ok = get(counts, "FAIL", 0) == 0 && get(counts, "MISSING", 0) == 0
    println(io, "SUMMARY\t", join(["$k=$(counts[k])" for k in sort(collect(keys(counts)))], " "), "\tVERDICT=", ok ? "REPRODUCES" : "DOES_NOT_REPRODUCE")
    return ok
end

if abspath(PROGRAM_FILE) == @__FILE__
    rep = compare_dirs(ARGS[1], ARGS[2])
    if length(ARGS) >= 3
        open(ARGS[3], "w") do io
            println(io, "file\tline\tcolumn\tverdict\tdetail")
            foreach(r -> println(io, join(r, '\t')), rep)
        end
    end
    exit(summarize(rep) ? 0 : 1)
end
