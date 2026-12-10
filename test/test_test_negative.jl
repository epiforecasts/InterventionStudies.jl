using DataFrames
using Distributions
using StableRNGs

@testset "TestNegativeOddsRatio by hand" begin
    data = DataFrame(
        vaccinated = vcat(fill(true, 30), fill(false, 70)),
        test_positive = vcat(fill(true, 10), fill(false, 20), fill(true, 40), fill(false, 30)),
    )
    r = estimate_effect(TestNegativeOddsRatio(), data)
    @test r.effect ≈ 1 - (10 * 30) / (20 * 40)
    se = sqrt(1 / 10 + 1 / 20 + 1 / 40 + 1 / 30)
    @test r.lower ≈ 1 - (10 * 30) / (20 * 40) * exp(1.959963984540054 * se)
end

# Lewnard, Tedijanto, Cowling and Lipsitch (2018): with a leaky vaccine of
# hazard ratio θ, a constant infection hazard λ and illness from other causes
# that does not depend on vaccination, the test-negative estimate from
# cumulative cases is 1 - (1 - exp(-θλt)) / (1 - exp(-λt)). With θ = 0.5 and
# t = 90 days the paper reports estimates 2.2%, 11.2% and 22.1% below the
# efficacy of 50% at λ = 0.001, 0.005 and 0.01 per day.
@testset "test-negative bias, Lewnard et al. (2018)" begin
    rng = StableRNG(21)
    theta, t, n = 0.5, 90.0, 400_000
    for (lambda, reported_bias) in ((0.001, 0.022), (0.005, 0.112), (0.01, 0.221))
        vaccinated = rand(rng, n) .< 0.5
        hazard = lambda .* ifelse.(vaccinated, theta, 1.0)
        infection = rand.(rng, Exponential.(1 ./ hazard))
        table = DataFrame(vaccinated = vaccinated, event_time = ifelse.(infection .<= t, infection, NaN))
        data = test_negative_data(
            rng, table; stop = t, other_illness_rate = 0.005, care_seeking = 0.6
        )
        expected = 1 - (1 - exp(-theta * lambda * t)) / (1 - exp(-lambda * t))
        @test ((1 - theta) - expected) / (1 - theta) ≈ reported_bias atol = 5.0e-4
        @test estimate_effect(TestNegativeOddsRatio(), data).effect ≈ expected atol = 0.02
    end

    # Care-seeking that differs with vaccination but not with the cause of
    # illness cancels in the odds ratio.
    vaccinated = rand(rng, n) .< 0.5
    infection = rand.(rng, Exponential.(1 ./ (0.005 .* ifelse.(vaccinated, theta, 1.0))))
    table = DataFrame(vaccinated = vaccinated, event_time = ifelse.(infection .<= t, infection, NaN))
    data = test_negative_data(
        rng, table; stop = t, other_illness_rate = 0.005,
        care_seeking = v -> v ? 0.8 : 0.4
    )
    expected = 1 - (1 - exp(-theta * 0.005 * t)) / (1 - exp(-0.005 * t))
    @test estimate_effect(TestNegativeOddsRatio(), data).effect ≈ expected atol = 0.03
end

@testset "care-seeking that depends on the cause of illness" begin
    rng = StableRNG(22)
    theta, lambda, t, n = 0.5, 0.005, 90.0, 400_000
    vaccinated = rand(rng, n) .< 0.5
    infection = rand.(rng, Exponential.(1 ./ (lambda .* ifelse.(vaccinated, theta, 1.0))))
    table = DataFrame(vaccinated = vaccinated, event_time = ifelse.(infection .<= t, infection, NaN))
    # Vaccinated cases seek care more often than unvaccinated ones, controls
    # equally, so the odds ratio is inflated by the ratio of the case rates.
    seeks(v, positive) = positive ? (v ? 0.9 : 0.45) : 0.3
    data = test_negative_data(
        rng, table; stop = t, other_illness_rate = 0.005, care_seeking = seeks
    )
    odds_ratio = (1 - exp(-theta * lambda * t)) / (1 - exp(-lambda * t))
    expected = 1 - 2 * odds_ratio
    @test estimate_effect(TestNegativeOddsRatio(), data).effect ≈ expected atol = 0.03
    @test count(data.test_positive) < nrow(data)
end
