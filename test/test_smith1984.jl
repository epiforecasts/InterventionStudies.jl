using DataFrames
using Distributions
using StableRNGs

# The two models of vaccine action in Smith, Rodrigues and Fine (1984), with a
# constant hazard `hazard` in the unvaccinated and `R` the relative risk.
# Model 1 multiplies the hazard of the vaccinated by R, so the proportion still
# free of disease at time T is exp(-R hazard T). Model 2 makes a proportion
# 1 - R fully immune and leaves the rest unaffected, so it is
# (1 - R) + R exp(-hazard T). Their measure from risks is one minus the ratio of
# attack rates, and their measure from rates recovers 1 - R under Model 1 only.
smith_free(model, R, hazard, T) =
    model == 1 ? exp(-R * hazard * T) : (1 - R) + R * exp(-hazard * T)

function smith_trial(rng, model; n, R, hazard, T)
    vaccinated = isodd.(1:n)
    rate = [v && model == 1 ? R * hazard : hazard for v in vaccinated]
    immune = [v && model == 2 && rand(rng) > R for v in vaccinated]
    t = [im ? Inf : rand(rng, Exponential(1 / r)) for (im, r) in zip(immune, rate)]
    return DataFrame(
        arm = ifelse.(vaccinated, "intervention", "control"), time = min.(t, T), event = t .<= T
    )
end

@testset "Smith, Rodrigues and Fine (1984)" begin
    R, hazard, n = 0.25, 0.2, 200_000
    rng = StableRNG(5)
    for T in (1.0, 6.0)
        expected_risk_measure = model ->
        1 - (1 - smith_free(model, R, hazard, T)) / (1 - smith_free(1, 1.0, hazard, T))
        for model in (1, 2)
            data = smith_trial(rng, model; n, R, hazard, T)
            counts = arm_counts(data; outcome = :event)
            @test estimate_effect(AttackRateRatio(), counts).effect ≈
                expected_risk_measure(model) atol = 0.02
        end
        # Under Model 1 the measure from rates is 1 - R at every T.
        data = smith_trial(rng, 1; n, R, hazard, T)
        @test estimate_effect(CoxHazardRatio(), data).effect ≈ 1 - R atol = 0.02
        @test estimate_effect(IncidenceRateRatio(), data).effect ≈ 1 - R atol = 0.02
        # Under Model 2 it is their Eq 4, from the expected cases and
        # person-years of their Appendix 1.
        cases = R * (1 - exp(-hazard * T))
        eq4 = 1 - cases / (hazard * T * (1 - R) + cases)
        data = smith_trial(rng, 2; n, R, hazard, T)
        @test estimate_effect(IncidenceRateRatio(), data).effect ≈ eq4 atol = 0.015
    end
    # Under Model 1 the measure from risks falls with follow-up; under Model 2
    # the measure from rates rises.
    risk_1 = [
        1 - (1 - smith_free(1, R, hazard, T)) / (1 - exp(-hazard * T)) for T in (1.0, 6.0)
    ]
    @test risk_1[2] < risk_1[1]
    rate_2 = [
        estimate_effect(CoxHazardRatio(), smith_trial(rng, 2; n, R, hazard, T)).effect
            for T in (1.0, 6.0)
    ]
    @test rate_2[2] > rate_2[1] + 0.05
end
