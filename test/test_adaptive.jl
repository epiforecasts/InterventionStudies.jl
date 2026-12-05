using DataFrames
using StableRNGs
using Statistics

@testset "adaptive trials" begin
    @test_throws ArgumentError FixedAllocation(1.0)
    @test_throws ArgumentError AdaptiveTrial(enrolment_rate = 0, enrolment_end = 10)

    # Everyone enrolled on day 0 and at risk on days 1 to 120 at a constant
    # daily hazard: the risk of a case is 1 - exp(-120 h) in the control arm
    # and 1 - exp(-120 (1 - e) h) in the intervention arm.
    design = AdaptiveTrial(; enrolment_rate = 20_000, enrolment_end = 1)
    result = simulate_trial(StableRNG(3), t -> 0.01, design; efficacy = 0.6, end_of_follow_up = 120)
    data = result.data
    risk(arm) = mean(data.event[data.arm .== arm])
    @test risk("control") ≈ 1 - exp(-1.2) atol = 0.015
    @test risk("intervention") ≈ 1 - exp(-0.48) atol = 0.015
    @test all(==(0.5), result.allocation)
    @test estimate_effect(CoxHazardRatio(entry = :entry), data).effect ≈ 0.6 atol = 0.03

    rng = StableRNG(4)
    better = (cases = (intervention = 5, control = 30), person_time = (intervention = 1000.0, control = 1000.0))
    @test InterventionStudies.allocation_probability(ThompsonAllocation(), rng, better) == 0.9
    even = (cases = (intervention = 0, control = 0), person_time = (intervention = 0.0, control = 0.0))
    @test InterventionStudies.allocation_probability(ThompsonAllocation(), rng, even) ≈ 0.5 atol = 0.05
end

# With a falling hazard and no vaccine effect, response-adaptive allocation
# makes the arms differ in when they were enrolled, so a pooled comparison of
# attack rates finds effects that are not there (Brittain and Proschan, 2016),
# while a Cox model on calendar time keeps its false-positive rate.
@testset "response-adaptive allocation under a time trend" begin
    declining = t -> 0.03 * exp(-t / 20)
    rng = StableRNG(5)
    rates = Dict{String, NTuple{2, Float64}}()
    for (name, rule) in (("fixed", FixedAllocation()), ("thompson", ThompsonAllocation()))
        design = AdaptiveTrial(; rule, enrolment_rate = 20, enrolment_end = 84)
        pooled = cox = 0
        for _ in 1:150
            data = simulate_trial(rng, declining, design; efficacy = 0.0, end_of_follow_up = 120).data
            a = estimate_effect(AttackRateRatio(), arm_counts(data; outcome = :event))
            c = estimate_effect(CoxHazardRatio(entry = :entry), data)
            pooled += !(a.lower <= 0 <= a.upper)
            cox += !(c.lower <= 0 <= c.upper)
        end
        rates[name] = (pooled / 150, cox / 150)
    end
    @test rates["fixed"][1] < 0.12
    @test rates["thompson"][1] > 0.4
    @test rates["thompson"][2] < 0.1
end
