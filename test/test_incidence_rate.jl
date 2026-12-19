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

    # Hand-computed: 1 case over 4 person-time against 2 over 3.
    data = DataFrame(
        arm = ["intervention", "intervention", "control", "control"],
        time = [1.0, 3.0, 2.0, 1.0], event = [true, false, true, true]
    )
    r = estimate_effect(IncidenceRateRatio(), data)
    @test r.effect ≈ 1 - (1 / 4) / (2 / 3)
    se = sqrt(1 + 1 / 2)
    z = quantile(Normal(), 0.975)
    @test r.lower ≈ 1 - exp(log(3 / 8) + z * se)
    @test r.upper ≈ 1 - exp(log(3 / 8) - z * se)
    @test InterventionStudies.log_ratio_se(IncidenceRateRatio(), data)[2] ≈ se

    # Late entry removes the time before entry from the person-time.
    late = hcat(data, DataFrame(start = [0.0, 1.0, 0.0, 0.0]))
    @test estimate_effect(IncidenceRateRatio(entry = :start), late).effect ≈
        1 - (1 / 3) / (2 / 3)
    late.start[1] = data.time[1] + 1
    @test_throws ArgumentError estimate_effect(IncidenceRateRatio(entry = :start), late)

    # Arms without cases.
    arm = data.arm
    none_x = DataFrame(; arm, data.time, event = [false, false, true, true])
    r = estimate_effect(IncidenceRateRatio(), none_x)
    @test r.effect == 1 && isnan(r.lower) && isnan(r.upper)
    none_0 = DataFrame(; arm, data.time, event = [true, false, false, false])
    r = estimate_effect(IncidenceRateRatio(), none_0)
    @test r.effect == -Inf && isnan(r.lower) && isnan(r.upper)
    @test all(isnan, estimate_effect(IncidenceRateRatio(), DataFrame(; arm, data.time, event = falses(4))))
    empty = DataFrame(arm = String[], time = Float64[], event = Bool[])
    @test all(isnan, estimate_effect(IncidenceRateRatio(), empty))
    @test_throws ArgumentError estimate_effect(IncidenceRateRatio(), data; level = 1.5)

    # Pooled by stratum: inverse-variance combination of the log rate ratios,
    # each with variance 1 / cases in the intervention arm + 1 / cases in the control arm.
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
