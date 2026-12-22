using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

struct BadAllocation <: AbstractAllocationRule
    value::Float64
end
InterventionStudies.allocation_probability(r::BadAllocation, rng, s) = r.value

@testset "adaptive trials under an external hazard" begin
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
    # Final size of an SIR epidemic with R0 = 2, averaged over outbreaks.
    attacks = map(31:38) do seed
        t = person_table(simulate(outbreak; n_initial = 20, rng = StableRNG(seed)))
        mean(.!isnan.(t.event_time[.!t.index]))
    end
    @test mean(attacks) ≈ 0.797 atol = 0.01
    @test 1 - exp(-sum(hazard)) ≈ attack

    # The hazard of the outbreak infects the people of a second model from
    # outside, with no transmission between them.
    steps = Steps(float.(1:length(hazard)), [hazard; 0.0])
    external(people) = ModelSpec(
        HouseholdProcess(
            ones(Int, people), Exponential(1.0);
            introductions = IntroductionHazard(rate = steps, until = float(length(hazard)))
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    vaccine(efficacy) = when -> MassVaccination(; eligibility_time = when, leaky_efficacy = efficacy)

    # Participants enrolled on day 0 and followed to the end share the risk of
    # the population.
    design = AdaptiveTrial(; enrolment_rate = 20_000, enrolment_end = 1)
    data = simulate_trial(StableRNG(32), external(n), design, vaccine(0.0); end_of_follow_up = 365).data
    @test mean(data.event) ≈ attack atol = 0.015

    # A leaky vaccine multiplies the hazard of the people dosed on each day by
    # one minus its efficacy, however many updates of the allocation follow.
    design = AdaptiveTrial(; enrolment_rate = 100, enrolment_end = 60)
    data = simulate_trial(StableRNG(34), external(n), design, vaccine(0.6); end_of_follow_up = 200).data
    @test estimate_effect(CoxHazardRatio(entry = :entry), data).effect ≈ 0.6 atol = 0.08

    # Thompson sampling allocates more participants to the arm with fewer
    # cases so far. Incidence changes during enrolment, and the arms are then
    # enrolled at different points of the epidemic. Pooled attack rates then
    # find effects where there are none; a Cox model on calendar time does not.
    false_positives = Dict{String, NTuple{2, Float64}}()
    rng = StableRNG(33)
    for (name, rule) in (("fixed", FixedAllocation()), ("thompson", ThompsonAllocation()))
        design = AdaptiveTrial(; rule, enrolment_rate = 15, enrolment_end = 60)
        pooled = cox = 0
        for _ in 1:150
            data = simulate_trial(rng, external(6000), design, vaccine(0.0); end_of_follow_up = 200).data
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

    for bad in (NaN, -0.1, 1.1)
        design = AdaptiveTrial(;
            rule = BadAllocation(bad), interval = 7, enrolment_rate = 20, enrolment_end = 28
        )
        @test_throws ArgumentError simulate_trial(
            StableRNG(1), external(6000), design, vaccine(0.5); end_of_follow_up = 60
        )
    end
end

# Final size of an SIR epidemic in which a share `immune` cannot be infected:
# the attack rate among the rest solves 1 - a = exp(-R0 (1 - immune) a).
function final_size_with_immune(r0, immune)
    a = 0.5
    for _ in 1:10_000
        a = 1 - exp(-r0 * (1 - immune) * a)
    end
    return a
end

@testset "adaptive trials that change the outbreak they run in" begin
    n = 20_000
    sir(r0) = ModelSpec(
        MixingProcess(; population = Population(n), rate = (a, b) -> r0 / 5.0 / n);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    vaccine(efficacy) = when -> MassVaccination(; eligibility_time = when, all_or_nothing_efficacy = efficacy, leaky_efficacy = 1.0)

    # Everyone not yet infected is enrolled on day 0 and half are vaccinated,
    # which halves the reproduction number among the rest.
    design = AdaptiveTrial(; enrolment_rate = 10n, enrolment_end = 1)
    control = Float64[]
    for seed in 1:4
        result = simulate_trial(StableRNG(seed), sir(4.0), design, vaccine(1.0); end_of_follow_up = 400, n_initial = 20)
        data = result.data
        @test size(data, 1) == n - 20
        @test !any(data.event[data.arm .== "intervention"])
        push!(control, mean(data.event[data.arm .== "control"]))
    end
    @test mean(control) ≈ final_size_with_immune(4.0, 0.5) atol = 0.02

    # With no effect, Thompson sampling enrols the arms at different points of
    # the epidemic, as against an external hazard.
    design = AdaptiveTrial(; rule = ThompsonAllocation(), enrolment_rate = 20, enrolment_end = 60)
    rng = StableRNG(41)
    pooled = cox = 0
    for _ in 1:150
        data = simulate_trial(rng, sir(2.0), design, vaccine(0.0); end_of_follow_up = 200, n_initial = 20).data
        a = estimate_effect(AttackRateRatio(), data)
        c = estimate_effect(CoxHazardRatio(entry = :entry), data)
        pooled += !(a.lower <= 0 <= a.upper)
        cox += !(c.lower <= 0 <= c.upper)
    end
    @test pooled / 150 > 0.4
    @test cox / 150 < 0.1
end

@testset "infection hazard from a table" begin
    table = DataFrame(event_time = [0.5, 0.2, 1.5, NaN], index = [false, true, false, false])
    @test infection_hazard(table) ≈ [-log(1 - 2 / 4), -log(1 - 1 / 2)]
    @test infection_hazard(table; exclude = :index) ≈ [-log(1 - 1 / 3), -log(1 - 1 / 2)]
    @test_throws ArgumentError infection_hazard(DataFrame(event_time = [-1.0]))
end

# A network model creates a person only once the outbreak reaches them.
# Enrolment draws from everyone, reached or not.
@testset "Adaptive trial in a network model" begin
    n = 4000
    # Twenty contacts each with a low chance of transmission on each, so that
    # few people are exposed more than once and the hazard ratio stays near
    # one minus the efficacy.
    contacts = [[mod1(i + k, n) for k in vcat(-150:15:-15, 15:15:150)] for i in 1:n]
    outbreak = ModelSpec(
        NetworkProcess(contacts, Exponential(50.0));
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    vaccine(efficacy) = when -> MassVaccination(; eligibility_time = when, leaky_efficacy = efficacy)
    design = AdaptiveTrial(; enrolment_rate = 100, enrolment_end = 20)
    run(rng, efficacy) = simulate_trial(
        rng, outbreak, design, vaccine(efficacy); end_of_follow_up = 150, n_initial = 40
    )

    trial = run(StableRNG(19), 0.6)
    people = individuals(trial.state)
    @test [p.id for p in people] == 1:n
    data = trial.data
    @test 0.9 * 2000 < nrow(data) <= 2000
    @test count(==("intervention"), data.arm) / nrow(data) ≈ 0.5 atol = 0.05
    @test 0 < count(is_vaccinated, people) <= 2000
    @test estimate_effect(CoxHazardRatio(entry = :entry), data).effect ≈ 0.6 atol = 0.1

    # A vaccine that protects fully leaves no case in the intervention arm.
    data = run(StableRNG(20), 1.0).data
    @test sum(data.event[data.arm .== "intervention"]) == 0
    @test sum(data.event[data.arm .== "control"]) > 20
end

@testset "adaptive trials with an event and a follow-up length" begin
    model = ModelSpec(
        HouseholdProcess(
            ones(Int, 5000), Exponential(1.0);
            introductions = IntroductionHazard(rate = 0.002, until = 200.0)
        );
        progression = [
            Transition(:onset; from = :infection, delay = 2.0, probability = 0.5),
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    vaccine(when) = MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
    design = AdaptiveTrial(; enrolment_rate = 20, enrolment_end = 60)
    infection = simulate_trial(StableRNG(1), model, design, vaccine; end_of_follow_up = 150)
    onset = simulate_trial(StableRNG(1), model, design, vaccine; end_of_follow_up = 150, event = :onset)
    @test 0 < sum(onset.data.event) < sum(infection.data.event)

    onsets = Dict(
        ind.id => ind.state[:onset_time]
            for ind in individuals(onset.state) if haskey(ind.state, :onset_time)
    )
    @test all(t -> t in values(onsets), onset.data.time[onset.data.event])

    fixed = AdaptiveTrial(; enrolment_rate = 20, enrolment_end = 60, follow_up = 30)
    data = simulate_trial(StableRNG(1), model, fixed, vaccine; end_of_follow_up = 150, event = :onset).data
    length_of_follow_up = data.time .- data.enrolment
    @test maximum(length_of_follow_up) <= 30
    @test maximum(length_of_follow_up[.!data.event]) == 30
    @test sum(data.event) < sum(onset.data.event)
end

@testset "adaptive trials leave out people whose follow-up ends by their entry" begin
    model = ModelSpec(
        HouseholdProcess(
            ones(Int, 2000), Exponential(1.0);
            introductions = IntroductionHazard(rate = 0.005, until = 200.0)
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    design = AdaptiveTrial(; enrolment_rate = 20, enrolment_end = 30, count_from = 10)
    vaccine(when) = MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
    data = simulate_trial(StableRNG(2), model, design, vaccine; end_of_follow_up = 35).data
    @test nrow(data) > 0
    @test all(data.time .> data.entry)
    @test estimate_effect(CoxHazardRatio(entry = :entry), data).effect isa Real
end

@testset "adaptive trials need a builder for the intervention" begin
    model = ModelSpec(
        MixingProcess(; population = Population(100), rate = (a, b) -> 0.001);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    design = AdaptiveTrial(; enrolment_rate = 5, enrolment_end = 10)
    iv = MassVaccination(; eligibility_time = 0.0, leaky_efficacy = 0.6)
    for given in (iv, [iv])
        @test_throws ArgumentError simulate_trial(StableRNG(1), model, design, given; end_of_follow_up = 20)
    end
    @test simulate_trial(
        StableRNG(1), model, design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6);
        end_of_follow_up = 20
    ) isa NamedTuple
end
