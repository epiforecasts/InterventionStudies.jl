using EpiBranch
using Distributions
using StableRNGs
using Statistics

function homogeneous_trial(design; efficacy, n = 3000, r0 = 2.0)
    base = ModelSpec(
        HomogeneousProcess(; transmission_rate = r0, population_size = n);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    return add_design(base, design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = efficacy))
end

@testset "EpiBranch trial with a Cox analysis" begin
    design = IndividuallyRandomised()
    model = homogeneous_trial(design; efficacy = 0.6)
    state = simulate(model; n_initial = 10, rng = StableRNG(2))
    data = trial_data(state, design; end_of_follow_up = 100.0)
    @test nrow(data) == 3000 - 10
    @test Set(data.arm) == Set(["intervention", "control"])
    @test all(data.time .>= 0)

    # Further columns are read from the simulation through person_table.
    symptomatic = add_design(
        ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 500);
            progression = [
                Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
                Transition(:symptomatic; from = :infection, delay = 0.0, probability = 0.5),
            ]
        ),
        design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
    )
    s = simulate(symptomatic; n_initial = 5, rng = StableRNG(3))
    kept = trial_data(s, design; end_of_follow_up = 100.0, columns = (:symptomatic,))
    table = person_table(s, design; columns = (:symptomatic,))
    enrolled = .!table.index
    @test isequal(kept.symptomatic, table.symptomatic[enrolled])
    @test any(!ismissing, kept.symptomatic) && any(ismissing, kept.symptomatic)
    # A column person_table builds is kept as built, as from the table.
    from_simulation = trial_data(s, design; end_of_follow_up = 100.0, columns = (:id, :event_time))
    from_table = trial_data(table, design; end_of_follow_up = 100.0, exclude = :index, columns = (:id, :event_time))
    @test isequal(from_simulation, from_table)
    @test count(from_simulation.event) > 0

    # Both arms share one force of infection, so the Cox estimate recovers the
    # efficacy of a leaky vaccine whatever the shape of the epidemic.
    run_trial = rng -> begin
        s = simulate(model; n_initial = 10, rng)
        d = trial_data(s, design; end_of_follow_up = 100.0)
        count(d.event) < 300 && return nothing
        estimate_effect(CoxHazardRatio(), d)
    end
    oc = operating_characteristics(run_trial, 60; truth = 0.6, rng = StableRNG(4))
    @test oc.n_analysed >= 45
    @test abs(oc.bias) < 0.02
    @test oc.coverage >= 0.85
    @test oc.power == 1
    @test_throws ArgumentError operating_characteristics(rng -> nothing, 0; truth = 0.5)

    # Deferred vaccination of the control arm ends follow-up for both arms.
    deferred = IndividuallyRandomised(control_intervention_time = 3.0)
    state = simulate(
        homogeneous_trial(deferred; efficacy = 0.6);
        n_initial = 10, rng = StableRNG(2)
    )
    data = trial_data(state, deferred; end_of_follow_up = 100.0)
    @test maximum(data.time) <= 3.0

    # Only the enrolled share of the population is allocated and analysed.
    @test_throws ArgumentError IndividuallyRandomised(participation = 0)
    partial = IndividuallyRandomised(participation = 0.2)
    state = simulate(
        homogeneous_trial(partial; efficacy = 0.6);
        n_initial = 10, rng = StableRNG(2)
    )
    table = person_table(state, partial)
    enrolled = table.arm .!= "not_enrolled"
    @test mean(enrolled) ≈ 0.2 atol = 0.03
    @test !any(table.vaccinated[.!enrolled])
    @test all(table.intervention_time[.!enrolled] .== Inf)
    data = trial_data(state, partial; end_of_follow_up = 100.0)
    @test nrow(data) == count(enrolled .& .!table.index)
end

# Lewnard et al. (2018) note that their closed form for the test-negative
# estimate holds with the cumulative hazard in place of λt when the force of
# infection varies over time, as it does over an outbreak.
@testset "EpiBranch outbreak with a test-negative study" begin
    theta = 0.5
    design = IndividuallyRandomised()
    model = homogeneous_trial(design; efficacy = 1 - theta, n = 20_000, r0 = 1.5)
    differences = map(1:12) do seed
        rng = StableRNG(seed)
        state = simulate(model; n_initial = 20, rng)
        table = person_table(state, design)
        @test nrow(table) == 20_000
        @test count(table.vaccinated) == count(coalesce.(table.arm .== "intervention", false))
        unvaccinated = table[.!table.vaccinated .& .!table.index, :]
        attack = count(!isnan, unvaccinated.event_time) / nrow(unvaccinated)
        attack < 0.05 && return NaN
        cumulative_hazard = -log(1 - attack)
        data = test_negative_data(
            rng, table; stop = 1000.0, other_illness = 0.01, exclude = :index
        )
        expected = 1 - (1 - exp(-theta * cumulative_hazard)) / (1 - exp(-cumulative_hazard))
        estimate_effect(TestNegativeOddsRatio(), data).effect - expected
    end
    # Outbreaks that die out early (NaN) are left out.
    @test count(!isnan, differences) >= 8
    @test mean(filter(!isnan, differences)) ≈ 0 atol = 0.02
end

# The columns that DailyTesting and InfectionAtTest read by default come from
# person_table.
@testset "EpiBranch outbreak with daily tests of current infection" begin
    model = ModelSpec(
        HomogeneousProcess(; transmission_rate = 1.5, population_size = 2000);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    table = person_table(simulate(model; n_initial = 20, rng = StableRNG(3)))
    infected = .!isnan.(table.event_time)
    @test count(infected) > 100
    @test table.infection_time[infected] == table.event_time[infected]
    @test all(table.recovery_time[infected] .> table.infection_time[infected])
    @test all(isnan, table.infection_time[.!infected])
    @test all(isnan, table.recovery_time[.!infected])

    data = test_negative_data(
        StableRNG(4), table; stop = 200.0, other_illness = EpisodicIllness(0.05, 5.0),
        testing = DailyTesting(), test = InfectionAtTest(), exclude = :index
    )
    rows = table[data.person, :]
    @test data.test_positive == (rows.infection_time .<= data.time .< rows.recovery_time)
    @test count(data.test_positive) > 100
    # Without other illness, each infection of d days gives ceil(d) tests.
    tested = test_negative_data(
        StableRNG(4), table; stop = 200.0, other_illness = 0.0, testing = DailyTesting(),
        test = InfectionAtTest(), exclude = :index
    )
    @test all(tested.test_positive)
    kept = infected .& .!table.index
    @test nrow(tested) == sum(ceil.(Int, table.recovery_time[kept] .- table.infection_time[kept]))

    # A model without a terminal step ends no infection: the recovery time is
    # `Inf` for everyone infected, an error where it would test each of them
    # daily until `stop`.
    endless = person_table(
        simulate(
            ModelSpec(HomogeneousProcess(; transmission_rate = 1.5, population_size = 2000));
            n_initial = 20, rng = StableRNG(3)
        )
    )
    infected = .!isnan.(endless.event_time)
    @test count(infected) > 100
    @test all(==(Inf), endless.recovery_time[infected])
    n = count(infected .& .!endless.index)
    for (testing, test) in ((DailyTesting(), CauseOfIllness()), (TestAtOnset(), InfectionAtTest()))
        @test_throws Regex("`recovery_time`.*not finite for $n people.*terminal step") test_negative_data(
            StableRNG(4), endless; stop = 200.0, other_illness = 0.0, testing, test, exclude = :index
        )
    end

    # Recovery counted from the onset of symptoms ends no asymptomatic
    # infection, so an error for these cases alone.
    asymptomatic = person_table(
        simulate(
            ModelSpec(
                HomogeneousProcess(; transmission_rate = 1.5, population_size = 2000);
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 2.0), prob_asymptomatic = 0.3),
                progression = [Recovery(delay = Exponential(5.0))]
            );
            n_initial = 20, rng = StableRNG(3)
        )
    )
    infected = .!isnan.(asymptomatic.event_time) .& .!asymptomatic.index
    n = count(infected .& isinf.(asymptomatic.recovery_time))
    @test 0 < n < count(infected)
    for (testing, test) in ((DailyTesting(), CauseOfIllness()), (TestAtOnset(), InfectionAtTest()))
        @test_throws Regex("`recovery_time`.*not finite for $n people.*terminal step") test_negative_data(
            StableRNG(4), asymptomatic; stop = 200.0, other_illness = 0.0, testing, test, exclude = :index
        )
    end

    # Counting cases from the onset of symptoms, these infections have no
    # event time, and InfectionAtTest still reads them when they are tested
    # for illness from another cause.
    onset = person_table(
        simulate(
            ModelSpec(
                HomogeneousProcess(; transmission_rate = 1.5, population_size = 2000);
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 2.0), prob_asymptomatic = 0.3),
                progression = [Recovery(delay = Exponential(5.0))]
            );
            n_initial = 20, rng = StableRNG(3)
        ); event = :onset
    )
    kept = .!onset.index
    @test all(isfinite, onset.recovery_time[kept .& .!isnan.(onset.event_time)])
    n = count(kept .& .!isnan.(onset.infection_time) .& isinf.(onset.recovery_time))
    @test n > 0
    @test_throws Regex("`recovery_time`.*not finite for $n people.*terminal step") test_negative_data(
        StableRNG(4), onset; stop = 200.0, other_illness = EpisodicIllness(0.05, 5.0),
        test = InfectionAtTest(), exclude = :index
    )
    # DailyTesting by cause reads the end of illness with the infection alone.
    @test nrow(
        test_negative_data(
            StableRNG(4), onset; stop = 200.0, other_illness = 0.0, testing = DailyTesting(), exclude = :index
        )
    ) > 0

    # Post-exposure vaccination stops an infection before onset and undoes the
    # steps after it, recovery included: the infection ends at the stop.
    stopped = simulate(
        ModelSpec(
            HomogeneousProcess(; transmission_rate = 1.5, population_size = 500);
            attributes = clinical_presentation(incubation_period = Gamma(4.0, 2.0)),
            progression = [Recovery(delay = Exponential(5.0), from = :infection)],
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.9, Exponential(0.5), Quarantine(duration = 0.0)),
                RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 0.9),
            ]
        );
        n_initial = 20, rng = StableRNG(3)
    )
    people = individuals(stopped)
    table = person_table(stopped)
    @test table.id == [ind.id for ind in people]
    stop_time = [EpiBranch.infection_aborted_time(ind) for ind in people]
    undone = isfinite.(stop_time) .& isinf.(outcome_time.(people))
    @test count(undone) > 0
    @test table.recovery_time[undone] == stop_time[undone]
    infected = .!isnan.(table.infection_time)
    @test all(isfinite, table.recovery_time[infected])
    @test all(table.recovery_time[infected] .<= stop_time[infected])
    # A step the stop undid is no event.
    recovered = person_table(stopped; event = :recovered)
    @test all(isnan, recovered.event_time[undone])
    @test all(isfinite, filter(!isnan, recovered.event_time))
    for (testing, test) in ((DailyTesting(), CauseOfIllness()), (DailyTesting(), InfectionAtTest()), (TestAtOnset(), InfectionAtTest()))
        @test nrow(
            test_negative_data(
                StableRNG(4), table; stop = 200.0, other_illness = EpisodicIllness(0.05, 5.0),
                testing, test, exclude = :index
            )
        ) > 0
    end
end

# A network model creates a person only once the outbreak reaches them. The
# study table still has a row for everyone.
@testset "EpiBranch network model with people the outbreak never reaches" begin
    n = 200
    contacts = [[mod1(i - 1, n), mod1(i + 1, n)] for i in 1:n]
    outbreak = ModelSpec(
        NetworkProcess(contacts, Exponential(20.0));
        progression = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)],
        attributes = clinical_presentation(; incubation_period = 2.0),
        interventions = [
            ContactTracing(;
                probability = 1.0, delay = 1.0, eligibility = OnSymptomOnset(), action = FlagOnly()
            ),
        ]
    )
    # Traced contacts in the intervention arm are vaccinated when traced.
    design = IndividuallyRandomised(; participation = 0.5)
    vaccine = when -> RingVaccination(; leaky_efficacy = 0.5, dose_delay = when)
    state = simulate(add_design(outbreak, design, vaccine); n_initial = 1, rng = StableRNG(3))
    @test state.cumulative_cases < n / 2
    table = person_table(state, design; columns = (:traced,))
    @test table.id == 1:n
    @test count(==("not_enrolled"), table.arm) / n ≈ 0.5 atol = 0.1
    traced = coalesce.(table.traced, false)
    @test 0 < count(traced) < n / 2
    @test table.vaccinated == (traced .& (table.arm .== "intervention"))

    # A table built from a paused run holds the allocations the run goes on
    # with.
    model = add_design(outbreak, design, vaccine)
    paused = simulate(model; n_initial = 20, rng = StableRNG(4), max_time = 6.0)
    interim = person_table(paused, design)
    @test interim.id == 1:n
    simulate(model, paused; max_time = 200.0)
    final = person_table(paused, design)
    @test final.arm == interim.arm
    @test count(!isnan, final.event_time) > count(!isnan, interim.event_time)
end

# Under common random numbers each person draws their allocation from a stream
# of their own: with no intervention to change the outbreak, enrolled people
# keep their arm whatever the participation.
@testset "allocation on common random numbers" begin
    base = ModelSpec(
        HomogeneousProcess(; transmission_rate = 2.0, population_size = 500);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    arms(design) = person_table(
        simulate(
            add_design(base, design, EpiBranch.AbstractIntervention[]);
            n_initial = 5, rng = CommonRandomNumbers(6)
        ),
        design
    ).arm
    everyone = arms(IndividuallyRandomised())
    half = arms(IndividuallyRandomised(participation = 0.5))
    enrolled = half .!= "not_enrolled"
    @test 0 < count(enrolled) < 500
    @test half[enrolled] == everyone[enrolled]
end

@testset "arrivals from IntroducedCases are not trial cases" begin
    design = IndividuallyRandomised()
    model = ModelSpec(
        HouseholdProcess(ones(Int, 2000), Exponential(1.0); introductions = IntroducedCases(rate = 5.0, until = 50.0));
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
        ]
    )
    m = add_design(model, design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 1.0))
    state = simulate(m; initial_cases = Int[], rng = StableRNG(1))
    @test any(ind -> get(ind.state, :index, false) === true, state.individuals)
    d = trial_data(state, design; end_of_follow_up = 60.0)
    @test !any(d.event)
end

struct UnsupportedUnit <: AbstractUnit end
struct UnsupportedDesign <: AbstractDesign end
InterventionStudies.allocation_unit(::UnsupportedDesign) = UnsupportedUnit()

@testset "EpiBranch rejects an unsupported allocation unit" begin
    base = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 100))
    err = try
        add_design(base, UnsupportedDesign(), when -> MassVaccination(; eligibility_time = when))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("UnsupportedUnit", err.msg)
end

@testset "vaccinated counts a dose under any label" begin
    design = IndividuallyRandomised()
    base = ModelSpec(
        HomogeneousProcess(; transmission_rate = 2.0, population_size = 300);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    for keywords in ((;), (; dose_label = :trial))
        model = add_design(base, design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6, keywords...))
        people = person_table(simulate(model; n_initial = 10, rng = StableRNG(2)), design)
        @test count(people.vaccinated) == count(==("intervention"), people.arm) > 0
    end
end

@testset "An unknown event name raises an error listing the events" begin
    model = ModelSpec(
        HomogeneousProcess(; transmission_rate = 2.0, population_size = 1000);
        progression = [
            Transition(:onset; from = :infection, delay = 1.0),
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    design = IndividuallyRandomised()
    model = add_design(model, design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6))
    sim = simulate(model; n_initial = 10, rng = StableRNG(2))
    err = try
        trial_data(sim, design; event = :symptom_onset, end_of_follow_up = 50.0)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(":onset", err.msg) && occursin(":recovered", err.msg)
    @test !occursin(":intervention,", err.msg) && !occursin(":intervention\n", err.msg) && !endswith(err.msg, ":intervention")
    @test_throws ArgumentError person_table(sim, design; event = :intervention)
    @test_throws ArgumentError person_table(sim, design; event = :symptom_onset)
    @test count(trial_data(sim, design; event = :onset, end_of_follow_up = 50.0).event) > 0
    @test length(person_table(sim, design; event = :infection).id) > 0
    # An event of an intervention is accepted before anyone has it.
    early = simulate(model; n_initial = 10, max_time = 0.0, rng = StableRNG(2))
    @test length(person_table(early, design; event = :vaccination).id) > 0

    adaptive = AdaptiveTrial(; enrolment_rate = 20, enrolment_end = 20)
    vaccine(when) = MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
    @test_throws ArgumentError simulate_trial(StableRNG(1), model, adaptive, vaccine; end_of_follow_up = 40, event = :symptom_onset)
end
