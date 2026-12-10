using DataFrames
using StableRNGs
using Statistics

@testset "external hazard" begin
    @test_throws ArgumentError ExternalHazard([0.1, -0.1]; population_size = 10)
    @test_throws ArgumentError ExternalHazard([0.1, NaN]; population_size = 10)
    @test_throws ArgumentError LeakyEffect(1.5)
    @test_throws ArgumentError AllOrNothingEffect(-0.1)
    @test_throws ArgumentError LeakyOrNothingEffect(0.5, 1.1)
    @test_throws ArgumentError LeakyOrNothingEffect(-0.5, 0.9)

    @testset "an infinite hazard infects everyone on that day" begin
        model = ExternalHazard(infection_hazard(DataFrame(event_time = [0.2, 0.5, 1.5])); population_size = 200)
        for effect in (LeakyEffect(0.9), AllOrNothingEffect(0.5))
            table = simulate_trial(StableRNG(3), model, IndividuallyRandomised(), effect)
            infected = table.event_time[(table.arm .== "control") .| (effect isa LeakyEffect)]
            @test all(t -> 0 <= t <= 2, infected)
        end
        # The intervention starts on the day of infinite hazard, so people
        # protected completely from then are the only ones to escape.
        model = ExternalHazard([0.3, Inf, 0.2]; population_size = 200)
        design = IndividuallyRandomised(intervention_time = 1.0)
        leaky = simulate_trial(StableRNG(4), model, design, LeakyEffect(0.9))
        @test all(t -> 0 < t <= 1, leaky.event_time)
        all_or_nothing = simulate_trial(StableRNG(4), model, design, AllOrNothingEffect(0.5))
        infected = .!isnan.(all_or_nothing.event_time)
        @test all(t -> 0 < t <= 1, all_or_nothing.event_time[infected])
        @test all(infected[all_or_nothing.arm .== "control"])
        @test 0 < count(.!infected) < count(all_or_nothing.arm .== "intervention")
    end

    @testset "infection times follow the daily hazard" begin
        # No infections on days 0 and 2, or after day 3.
        model = ExternalHazard([0.0, 0.5, 0.0, 1.0]; population_size = 50_000)
        table = simulate_trial(StableRNG(1), model, IndividuallyRandomised(), LeakyEffect(0.0))
        t = filter(!isnan, table.event_time)
        @test !any(t .< 1) && !any(2 .< t .< 3) && !any(t .> 4)
        @test mean(.!isnan.(table.event_time)) ≈ 1 - exp(-1.5) atol = 0.01
        @test mean(table.event_time .<= 1.5) ≈ 1 - exp(-0.25) atol = 0.01
        @test all(table.index .== false)
    end

    @testset "the effect applies from the intervention time" begin
        hazard = fill(0.02, 100)
        n = 40_000
        risk(h) = 1 - exp(-h)
        design = IndividuallyRandomised(; intervention_time = 30.5)
        model = ExternalHazard(hazard; population_size = n)
        for (effect, risk_treated) in (
                (LeakyEffect(0.6), risk(0.02 * 30.5 + 0.4 * 0.02 * 69.5)),
                (AllOrNothingEffect(0.6), 0.4 * risk(2.0) + 0.6 * risk(0.02 * 30.5)),
                (
                    LeakyOrNothingEffect(0.8, 0.7),
                    0.3 * risk(2.0) + 0.7 * risk(0.02 * 30.5 + 0.2 * 0.02 * 69.5),
                ),
            )
            table = simulate_trial(StableRNG(2), model, design, effect)
            infected = .!isnan.(table.event_time)
            @test mean(infected[table.arm .== "control"]) ≈ risk(2.0) atol = 0.015
            @test mean(infected[table.arm .== "intervention"]) ≈ risk_treated atol = 0.015
            @test all(table.vaccinated .== (table.arm .== "intervention"))
        end
    end

    # Under a hazard that varies over time, the ratio of attack rates of a
    # leaky intervention depends on the cumulative hazard H over follow-up,
    # while the ratio of cumulative hazards recovers the efficacy.
    @testset "trial estimates under a time-varying hazard" begin
        hazard = [0.08 * exp(-((d - 40) / 15)^2) for d in 0:99]
        H = sum(hazard)
        efficacy = 0.9
        expected = 1 - (1 - exp(-(1 - efficacy) * H)) / (1 - exp(-H))
        model = ExternalHazard(hazard; population_size = 20_000)
        design = IndividuallyRandomised()
        attack, cumulative = Float64[], Float64[]
        rng = StableRNG(3)
        for _ in 1:20
            data = trial_data(simulate_trial(rng, model, design, LeakyEffect(efficacy)), design; end_of_follow_up = 100.0)
            push!(attack, estimate_effect(AttackRateRatio(), data).effect)
            push!(cumulative, estimate_effect(CumulativeHazardRatio(), data).effect)
        end
        @test expected < efficacy - 0.05
        @test mean(attack) ≈ expected atol = 0.005
        @test mean(cumulative) ≈ efficacy atol = 0.005
    end

    @testset "enrols a share of the population" begin
        model = ExternalHazard(fill(0.01, 50); population_size = 20_000)
        design = IndividuallyRandomised(; participation = 0.1)
        @test_throws ArgumentError IndividuallyRandomised(; participation = 0)
        table = simulate_trial(StableRNG(5), model, design, LeakyEffect(0.5))
        enrolled = table.arm .!= "not_enrolled"
        @test mean(enrolled) ≈ 0.1 atol = 0.01
        @test !any(table.eligible[.!enrolled]) && !any(table.vaccinated[.!enrolled])
        data = trial_data(table, design; end_of_follow_up = 50.0)
        @test nrow(data) == count(enrolled)
        @test Set(data.arm) == Set(["intervention", "control"])
    end

    @testset "refuses a unit it does not support" begin
        model = ExternalHazard([0.1]; population_size = 10)
        @test_throws ArgumentError simulate_trial(StableRNG(4), model, ClusterRandomised(), LeakyEffect(0.5))
    end
end
