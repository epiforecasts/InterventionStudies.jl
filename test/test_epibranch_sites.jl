using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

# Final size of an SIR epidemic: the attack rate solves 1 - a = exp(-R0 a).
function sir_final_size(r0)
    a = 0.9
    for _ in 1:10_000
        a = 1 - exp(-r0 * a)
    end
    return a
end

@testset "EpiBranch epidemics at several sites" begin
    r0 = [1.5, 2.0, 2.5, 3.0]
    m = 4000
    outbreak = ModelSpec(
        MixingProcess(;
            population = Population(fill(m, length(r0))), mixing_by = (:community,),
            rate = (a, b) -> a == b ? r0[only(a)] / m : 0.0
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    scenarios = map(1:4) do seed
        state = simulate(outbreak; initial_cases = [c * m + i for c in 0:3 for i in 1:20], rng = StableRNG(seed))
        site_hazards(person_table(state; columns = (:community,)); site = :community, exclude = :index)
    end
    # Near R0 = 1 the final size in 4000 people varies by about 0.03 between
    # runs, so the mean over the runs is compared.
    for (site, r) in enumerate(r0)
        risks = [site_risk(hazards[site], 0, length(hazards[site])) for hazards in scenarios]
        @test mean(risks) ≈ sir_final_size(r) atol = 0.03
    end
    @test rank_sites(scenarios, 0, 365) == [4, 3, 2, 1]
end

@testset "individually randomised trial at several sites under an external hazard" begin
    rates = [0.01, 0.002]
    sizes = [4000, 12_000]
    site_of = reduce(vcat, fill(s, m) for (s, m) in enumerate(sizes))
    efficacy, follow_up = 0.5, 30.0
    model = ModelSpec(
        HouseholdProcess(
            ones(Int, sum(sizes)), Exponential(1.0);
            introductions = IntroductionHazard(rate = rates[site_of], until = follow_up)
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ],
        attributes = [(rng, ind) -> (ind.state[:community] = site_of[ind.id])]
    )
    design = IndividuallyRandomised(participation = 0.5)
    trial = add_design(
        model, design,
        when -> MassVaccination(; eligibility_time = when, leaky_efficacy = efficacy)
    )
    runs = map(1:4) do seed
        data = trial_data(simulate(trial; rng = StableRNG(seed)), design; end_of_follow_up = follow_up)
        (; control = data.event[data.arm .== "control"], intervention = data.event[data.arm .== "intervention"])
    end
    # Participants are half of each site, split evenly between the arms.
    expected(factor) = sum(m * 0.25 * (1 - exp(-factor * r * follow_up)) for (m, r) in zip(sizes, rates)) /
        (0.25 * sum(sizes))
    @test mean(sum(r.control) / length(r.control) for r in runs) ≈ expected(1.0) rtol = 0.03
    @test mean(sum(r.intervention) / length(r.intervention) for r in runs) ≈ expected(1 - efficacy) rtol = 0.03
    @test mean(length(r.control) + length(r.intervention) for r in runs) ≈ 8000 rtol = 0.02
end
