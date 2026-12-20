using DataFrames
using Distributions
using StableRNGs

@testset "Incidence rate ratio" begin
    rng = StableRNG(11)
    # Leaky vaccine, constant hazard: recovers the efficacy at any follow-up.
    for follow_up in (1.0, 20.0)
        arm = [isodd(i) ? "intervention" : "control" for i in 1:40_000]
        t = rand.(rng, Exponential.(1 ./ [a == "intervention" ? 0.02 : 0.05 for a in arm]))
        data = DataFrame(; arm, time = min.(t, follow_up), event = t .<= follow_up)
        r = estimate_effect(IncidenceRateRatio(), data)
        @test r.effect ≈ 0.6 atol = 0.03
        @test r.lower < r.effect < r.upper
    end

    data = DataFrame(
        arm = ["intervention", "intervention", "control", "control"],
        time = [1.0, 3.0, 2.0, 1.0], event = [true, false, true, true]
    )
    z = quantile(Normal(), 0.975)
    empty = DataFrame(arm = String[], time = Float64[], event = Bool[])
    @test all(isnan, estimate_effect(IncidenceRateRatio(), empty))
    @test_throws ArgumentError estimate_effect(IncidenceRateRatio(), data; level = 1.5)

    # Pooling across strata: inverse-variance weighted mean of the log rate ratios.
    # Each has variance 1 / (intervention cases) + 1 / (control cases).
    second = DataFrame(
        arm = ["intervention", "intervention", "control", "control", "control"],
        time = [2.0, 3.0, 1.0, 1.0, 2.0], event = [true, true, true, true, true]
    )
    stratified = vcat(
        hcat(data, DataFrame(stratum = fill(1, 4))),
        hcat(second, DataFrame(stratum = fill(2, 5)))
    )
    pooled = estimate_effect(InverseVarianceMeta(IncidenceRateRatio(); strata = :stratum), stratified)
    log_ratios = [log((1 / 4) / (2 / 3)), log((2 / 5) / (3 / 4))]
    weights = 1 ./ [1 / 1 + 1 / 2, 1 / 2 + 1 / 3]
    log_ratio = sum(weights .* log_ratios) / sum(weights)
    se = 1 / sqrt(sum(weights))
    @test pooled.effect ≈ 1 - exp(log_ratio)
    @test pooled.lower ≈ 1 - exp(log_ratio + z * se)
    @test pooled.upper ≈ 1 - exp(log_ratio - z * se)
end
