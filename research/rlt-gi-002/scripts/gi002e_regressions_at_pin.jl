# RLT-GI-002E — run the proposed regression tests against the UNMODIFIED pin.
# Expected: the tests for the confirmed defects fail here and pass on branch
# rlt-gi-002-upstream-proposal; the splitting tests pass at both.
# The test summary is the evidence; a failing summary is the expected outcome.
using Test
try
    include(joinpath(@__DIR__, "..", "proposed", "regression_tests.jl"))
catch e
    e isa Test.TestSetException || rethrow()
    println("EXPECTED AT PIN: ", sprint(showerror, e))
end
