using DataFrames
using Distributions
using StableRNGs

# Exponential event times with a known hazard ratio, censored at a fixed time:
# the Cox estimate should recover one minus the hazard ratio.
function exponential_trial(rng; n, hazard, efficacy, follow_up)
    arm = [isodd(i) ? "vaccine" : "control" for i in 1:n]
    rate = [a == "vaccine" ? (1 - efficacy) * hazard : hazard for a in arm]
    t = rand.(rng, Exponential.(1 ./ rate))
    return DataFrame(arm = arm, time = min.(t, follow_up), event = t .<= follow_up)
end

@testset "Cox hazard ratio" begin
    rng = StableRNG(3)
    data = exponential_trial(rng; n = 20_000, hazard = 0.05, efficacy = 0.6, follow_up = 20.0)
    r = estimate_efficacy(CoxHazardRatio(), data)
    @test r.efficacy ≈ 0.6 atol = 0.02
    @test r.lower < r.efficacy < r.upper

    covered = count(1:400) do _
        d = exponential_trial(rng; n = 1000, hazard = 0.05, efficacy = 0.6, follow_up = 20.0)
        e = estimate_efficacy(CoxHazardRatio(), d)
        e.lower <= 0.6 <= e.upper
    end
    @test 0.92 <= covered / 400 <= 0.98

    no_cases = DataFrame(arm = ["vaccine", "control"], time = [1.0, 0.5], event = [false, true])
    @test all(isnan, estimate_efficacy(CoxHazardRatio(), no_cases))
end
