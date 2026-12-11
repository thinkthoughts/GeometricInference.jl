# RLT-GI-003 — compare two bit-exact trajectories written by run_case.jl.
# Reports: first step with any bit difference, the ULP distance there, the
# first step where the mean (stiff coordinate, target-std units) differs by
# ≥ 1e-6 and ≥ 0.1, and both terminal metric lines.

function load(path)
    hdr = String[]; rows = Vector{Vector{Float64}}()
    for l in eachline(path)
        if startswith(l, "#")
            push!(hdr, l); continue
        end
        f = split(l, '\t')
        push!(rows, [reinterpret(Float64, parse(UInt64, x; base=16)) for x in f[2:end]])
    end
    return hdr, rows
end

ulps(a, b) = (isfinite(a) && isfinite(b)) ? abs(reinterpret(Int64, a) - reinterpret(Int64, b)) : -1

function traj_diff(a, b; sd1)
    ha, A = load(a); hb, B = load(b)
    n = min(length(A), length(B))
    first_bit = 0; ulp_at = 0; first_1e6 = 0; first_01 = 0
    for i in 1:n
        if first_bit == 0 && A[i] != B[i]
            first_bit = i
            ulp_at = maximum(ulps(x, y) for (x, y) in zip(A[i], B[i]))
        end
        d = abs(A[i][1] - B[i][1]) * sd1
        first_1e6 == 0 && d >= 1e-6 && (first_1e6 = i)
        first_01 == 0 && d >= 0.1 && (first_01 = i)
    end
    term(h) = replace(split(h[2], "terminal\t")[2], '\t' => ' ')
    return (first_bit=first_bit, ulp_at_first=ulp_at, first_1e6=first_1e6, first_01=first_01,
            terminal_a=term(ha), terminal_b=term(hb), env_b=hb[1])
end

if abspath(PROGRAM_FILE) == @__FILE__
    r = traj_diff(ARGS[1], ARGS[2]; sd1=parse(Float64, ARGS[3]))
    println(join(string.(values(r)), '\t'))
end
