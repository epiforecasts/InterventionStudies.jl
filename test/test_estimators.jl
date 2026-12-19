using DataFrames
using Distributions
using StableRNGs

@testset "estimate by hand" begin
    c = ArmCounts(20, 200, 50, 200)
    r = estimate_effect(AttackRateRatio(), c)
    @test r.effect ≈ 1 - 0.1 / 0.25
    se = sqrt(1 / 20 - 1 / 200 + 1 / 50 - 1 / 200)
    @test r.lower ≈ 1 - 0.4 * exp(1.959963984540054 * se)
    @test r.upper ≈ 1 - 0.4 * exp(-1.959963984540054 * se)

    h = estimate_effect(CumulativeHazardRatio(), c)
    @test h.effect ≈ 1 - log(0.9) / log(0.75)
    @test h.lower < h.effect < h.upper

    @test estimate_effect(AttackRateRatio(), c; level = 0.5).upper < r.upper
    @test_throws ArgumentError estimate_effect(AttackRateRatio(), c; level = 1.0)

    none = estimate_effect(AttackRateRatio(), ArmCounts(0, 100, 10, 100))
    @test none.effect == 1
    @test isnan(none.lower) && isnan(none.upper)
    all_cases = estimate_effect(CumulativeHazardRatio(), ArmCounts(5, 100, 100, 100))
    @test isnan(all_cases.lower) && isnan(all_cases.upper)
end

# Independent outcomes with known risks: each estimator's interval should
# cover the efficacy it targets at close to the nominal rate.
@testset "interval coverage, independent outcomes" begin
    rng = StableRNG(11)
    n, p_control, efficacy, reps = 500, 0.3, 0.6, 4000
    targets = (
        (AttackRateRatio(), (1 - efficacy) * p_control),
        (CumulativeHazardRatio(), 1 - (1 - p_control)^(1 - efficacy)),
    )
    for (estimator, p_treated) in targets
        covered = count(1:reps) do _
            c = ArmCounts(
                rand(rng, Binomial(n, p_treated)), n,
                rand(rng, Binomial(n, p_control)), n
            )
            r = estimate_effect(estimator, c)
            r.lower <= efficacy <= r.upper
        end
        @test 0.93 <= covered / reps <= 0.97
    end
end

@testset "IncidenceRateRatio by hand" begin
    data = DataFrame(
        arm = vcat(fill("intervention", 4), fill("control", 4)),
        time = [1.0, 2.0, 3.0, 4.0, 0.5, 1.0, 2.0, 4.0],
        event = [true, false, false, false, true, true, true, false],
    )
    r = estimate_effect(IncidenceRateRatio(), data)
    @test r.effect ≈ 1 - (1 / 10) / (3 / 7.5)
    se = sqrt(1 / 1 + 1 / 3)
    @test r.lower ≈ 1 - (1 / 10) / (3 / 7.5) * exp(1.959963984540054 * se)
    @test r.upper ≈ 1 - (1 / 10) / (3 / 7.5) * exp(-1.959963984540054 * se)

    # Rows entering the risk set later contribute person-time from entry.
    data.entry = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0]
    @test estimate_effect(IncidenceRateRatio(; entry = :entry), data).effect ≈
        1 - (1 / 7) / (3 / 5.5)
    data.entry[1] = 1.5
    @test_throws ArgumentError estimate_effect(IncidenceRateRatio(; entry = :entry), data)

    data.event[1] = false
    none = estimate_effect(IncidenceRateRatio(), data)
    @test none.effect == 1
    @test isnan(none.lower) && isnan(none.upper)
    @test InterventionStudies.log_ratio_se(IncidenceRateRatio(), data) == (-Inf, Inf)

    data.event[1] = true
    data.event[5:7] .= false
    no_control = estimate_effect(IncidenceRateRatio(), data)
    @test no_control.effect == -Inf
    @test isnan(no_control.lower) && isnan(no_control.upper)
    @test InterventionStudies.log_ratio_se(IncidenceRateRatio(), data) == (Inf, Inf)

    data.event[1] = false
    neither = estimate_effect(IncidenceRateRatio(), data)
    @test isnan(neither.effect) && isnan(neither.lower) && isnan(neither.upper)
end

@testset "IncidenceRateRatio interval coverage, constant hazards" begin
    rng = StableRNG(12)
    n, hazard, efficacy, follow_up, reps = 300, 0.2, 0.6, 3.0, 2000
    covered = count(1:reps) do _
        rates = vcat(fill(hazard * (1 - efficacy), n), fill(hazard, n))
        t = rand.(rng, Exponential.(1 ./ rates))
        data = DataFrame(
            arm = vcat(fill("intervention", n), fill("control", n)),
            time = min.(t, follow_up), event = t .<= follow_up,
        )
        r = estimate_effect(IncidenceRateRatio(), data)
        r.lower <= efficacy <= r.upper
    end
    @test 0.93 <= covered / reps <= 0.97
end
