using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

@testset "adaptive trials in a simulated EpiBranch outbreak" begin
    n = 20_000
    outbreak = ModelSpec(
        MixingProcess(; population = Population(n), rate = (a, b) -> 2.0 / 5.0 / n);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    state = simulate(outbreak; n_initial = 20, rng = StableRNG(31))
    table = person_table(state)
    hazard = infection_hazard(table; exclude = :index)
    attack = mean(.!isnan.(table.event_time[.!table.index]))
    # Final size of an SIR epidemic with R0 = 2.
    @test attack ≈ 0.797 atol = 0.02
    @test 1 - exp(-sum(hazard)) ≈ attack

    # Participants enrolled on day 0 and followed to the end share the risk of
    # the population.
    design = AdaptiveTrial(; enrolment_rate = 20_000, enrolment_end = 1)
    data = simulate_trial(StableRNG(32), hazard, design; efficacy = 0.0, end_of_follow_up = 365).data
    @test mean(data.event) ≈ attack atol = 0.015

    # Thompson sampling allocates more participants to the arm with fewer
    # cases so far. Incidence changes during enrolment, and the arms are then
    # enrolled at different points of the epidemic. Pooled attack rates then
    # find effects where there are none; a Cox model on calendar time does not.
    false_positives = Dict{String, NTuple{2, Float64}}()
    rng = StableRNG(33)
    for (name, rule) in (("fixed", FixedAllocation()), ("thompson", ThompsonAllocation()))
        design = AdaptiveTrial(; rule, enrolment_rate = 20, enrolment_end = 60)
        pooled = cox = 0
        for _ in 1:150
            data = simulate_trial(rng, hazard, design; efficacy = 0.0, end_of_follow_up = 200).data
            a = estimate_effect(AttackRateRatio(), data)
            c = estimate_effect(CoxHazardRatio(entry = :entry), data)
            pooled += !(a.lower <= 0 <= a.upper)
            cox += !(c.lower <= 0 <= c.upper)
        end
        false_positives[name] = (pooled / 150, cox / 150)
    end
    @test false_positives["fixed"][1] < 0.12
    @test false_positives["thompson"][1] > 0.4
    @test false_positives["thompson"][2] < 0.1
end

@testset "infection hazard from a table" begin
    table = DataFrame(event_time = [0.5, 0.2, 1.5, NaN], index = [false, true, false, false])
    @test infection_hazard(table) ≈ [-log(1 - 2 / 4), -log(1 - 1 / 2)]
    @test infection_hazard(table; exclude = :index) ≈ [-log(1 - 1 / 3), -log(1 - 1 / 2)]
    @test_throws ArgumentError infection_hazard(DataFrame(event_time = [-1.0]))
end
