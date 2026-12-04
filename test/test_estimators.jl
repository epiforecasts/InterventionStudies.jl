using Distributions
using StableRNGs

@testset "estimate by hand" begin
    c = ArmCounts(20, 200, 50, 200)
    r = estimate_efficacy(AttackRateRatio(), c)
    @test r.efficacy ≈ 1 - 0.1 / 0.25
    se = sqrt(1 / 20 - 1 / 200 + 1 / 50 - 1 / 200)
    @test r.lower ≈ 1 - 0.4 * exp(1.959963984540054 * se)
    @test r.upper ≈ 1 - 0.4 * exp(-1.959963984540054 * se)

    h = estimate_efficacy(CumulativeHazardRatio(), c)
    @test h.efficacy ≈ 1 - log(0.9) / log(0.75)
    @test h.lower < h.efficacy < h.upper

    @test estimate_efficacy(AttackRateRatio(), c; level = 0.5).upper < r.upper
    @test_throws ArgumentError estimate_efficacy(AttackRateRatio(), c; level = 1.0)

    none = estimate_efficacy(AttackRateRatio(), ArmCounts(0, 100, 10, 100))
    @test none.efficacy == 1
    @test isnan(none.lower) && isnan(none.upper)
    all_cases = estimate_efficacy(CumulativeHazardRatio(), ArmCounts(5, 100, 100, 100))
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
            r = estimate_efficacy(estimator, c)
            r.lower <= efficacy <= r.upper
        end
        @test 0.93 <= covered / reps <= 0.97
    end
end
