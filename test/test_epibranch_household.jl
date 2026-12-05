using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

# In a household of two, the index case infects the other member if a contact
# comes before the index recovers: with contact rate beta and recovery rate
# gamma, with probability beta / (beta + gamma). An all-or-nothing vaccine
# given at time 0 removes a share `efficacy` of the members at risk. The risk
# ratio between vaccinated and unvaccinated households is then 1 - efficacy.
@testset "EpiBranch household-randomised trial against the secondary attack rate" begin
    beta, gamma, efficacy, households = 0.5, 1.0, 0.6, 4000
    outbreak = ModelSpec(
        HouseholdProcess(fill(2, households), Exponential(1 / beta));
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1 / gamma), terminal = true),
        ]
    )
    design = ClusterRandomised(; cluster = :household)
    model = add_design(
        outbreak, design,
        when -> MassVaccination(; eligibility_time = when, efficacy, mode = AllOrNothingMode())
    )
    state = simulate(model; rng = StableRNG(1))
    data = trial_data(state, design; end_of_follow_up = 1000.0)
    @test all(length(unique(g.arm)) == 1 for g in groupby(data, :cluster))
    @test nrow(data) == households
    risk(arm) = mean(data.event[data.arm .== arm])
    p = beta / (beta + gamma)
    @test risk("control") ≈ p atol = 4 * sqrt(p * (1 - p) / (households / 2))
    estimate = estimate_effect(AttackRateRatio(), arm_counts(data; outcome = :event))
    @test estimate.lower < efficacy < estimate.upper
end

# A trace action that records enrolment in a ring trial and changes nothing
# else for the person traced.
struct Enrol <: EpiBranch.TraceAction end
EpiBranch.apply_trace!(::Enrol, contact, state, trace_time, rng) =
    (contact.state[:traced] = true; nothing)

@testset "EpiBranch ring trial with households as rings" begin
    design = RingTrial(; intervention_delay = 1.0, control_intervention_delay = 22.0)
    outbreak = ModelSpec(
        HouseholdProcess(fill(6, 300), Exponential(4.0));
        attributes = [clinical_presentation(incubation_period = Gamma(4.0, 2.0))],
        progression = [
            Transition(:infectious; from = :infection, delay = (rng, ind) -> ind.state[:incubation_period]),
            Transition(:recovered; from = :infectious, delay = Exponential(5.0), terminal = true),
        ],
        interventions = [
            Isolation(; delay = Exponential(2.0), duration = Inf),
            ContactTracing(;
                probability = 1.0, delay = 0.0, eligibility = OnIsolation(),
                action = Enrol(), depth = 1
            ),
        ]
    )
    model = add_design(
        outbreak, design, when -> RingVaccination(; efficacy = 0.7, dose_delay = when)
    )
    state = simulate(model; rng = StableRNG(2))
    people = individuals(state)
    table = person_table(state, design)
    enrolled = table[.!ismissing.(table.arm), :]
    @test nrow(enrolled) > 0
    household(id) = people[id].state[:household]
    # A ring is the household of the case that enrolled it, found when that
    # case was isolated.
    @test all(household.(enrolled.id) .== household.(enrolled.cluster))
    @test enrolled.enrolment_time ≈ [isolation_time(people[c]) for c in enrolled.cluster]
    @test all(length(unique(g.arm)) == 1 for g in groupby(enrolled, :cluster))
    @test enrolled.intervention_time .- enrolled.enrolment_time ≈
        ifelse.(enrolled.arm .== "intervention", 1.0, 22.0)
end

# In households of two the index case is the only source of infection for the
# other member. The secondary attack rate is then beta / (beta + gamma). An
# all-or-nothing vaccine given at time 0 lowers it by a factor 1 - efficacy.
@testset "EpiBranch case-ascertained household study" begin
    beta, gamma, efficacy, households = 0.5, 1.0, 0.6, 6000
    outbreak = ModelSpec(
        HouseholdProcess(fill(2, households), Exponential(1 / beta));
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1 / gamma), terminal = true),
        ]
    )
    design = IndividuallyRandomised()
    model = add_design(
        outbreak, design,
        when -> MassVaccination(; eligibility_time = when, efficacy, mode = AllOrNothingMode())
    )
    state = simulate(model; rng = StableRNG(3))
    table = person_table(state, design; columns = (:household,))
    data = case_ascertained_data(StableRNG(4), table; ascertainment = 0.5, follow_up = 100.0)
    @test nrow(data) ≈ households / 2 rtol = 0.05
    p = beta / (beta + gamma)
    risk(arm) = mean(data.event[data.arm .== arm])
    @test risk("control") ≈ p atol = 4 * sqrt(p * (1 - p) / (households / 4))
    estimate = estimate_effect(AttackRateRatio(), data)
    @test estimate.lower < efficacy < estimate.upper
end
