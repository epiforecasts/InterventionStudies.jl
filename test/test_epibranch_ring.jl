using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

# Contacts traced at depth one are exposed only by the index case, at times
# that do not depend on the arm of the ring. The index case is not isolated
# and keeps exposing them after the ring is enrolled. Among ring members at
# risk at enrolment, the risk of infection before the delayed arm is
# vaccinated is then 1 - efficacy times as high in the immediate arm as in the
# delayed arm.
@testset "EpiBranch ring trial with rings formed by tracing" begin
    efficacy = 0.7
    design = RingTrial(; control_intervention_delay = 21.0)
    outbreak = ModelSpec(
        BranchingProcess(Poisson(20.0), Exponential(10.0));
        attributes = [
            clinical_presentation(incubation_period = LogNormal(1.0, 0.4));
            transmission_traits(susceptibility = 0.08)
        ],
        interventions = [
            ContactTracing(;
                probability = 1.0, delay = Exponential(1.0),
                eligibility = OnSymptomOnset(), action = FlagOnly(), depth = 1
            ),
        ]
    )
    model = add_design(outbreak, design, when -> RingVaccination(; leaky_efficacy = efficacy, dose_delay = when))

    estimates = Float64[]
    for seed in 1:20
        state = simulate(model; max_cases = 400, rng = StableRNG(seed))
        table = person_table(state, design)
        enrolled = table[.!ismissing.(table.arm), :]
        @test all(length(unique(g.arm)) == 1 for g in groupby(enrolled, :cluster))
        @test enrolled.intervention_time .- enrolled.enrolment_time ≈
            ifelse.(enrolled.arm .== "intervention", 0.0, 21.0)
        data = trial_data(state, design; count_from = 0.0, count_until = 21.0)
        push!(estimates, estimate_effect(AttackRateRatio(), arm_counts(data)).effect)
    end
    # Outbreaks that die out with a ring or two have no estimate.
    finite = filter(isfinite, estimates)
    @test length(finite) >= 10
    @test median(finite) ≈ efficacy atol = 0.05
end

@testset "add_design with rings needs an intervention builder" begin
    outbreak = ModelSpec(BranchingProcess(Poisson(20.0), Exponential(10.0)))
    iso = Isolation(; delay = 0.0, duration = Inf)
    @test_throws ArgumentError add_design(outbreak, RingTrial(), iso)
    @test_throws ArgumentError add_design(outbreak, RingTrial(), [iso])
    @test add_design(outbreak, RingTrial(), when -> iso) isa ModelSpec
end

struct NamedRings <: AbstractDesign
    units::Vector{Int}
end
InterventionStudies.allocation_unit(::NamedRings) = Rings()
function InterventionStudies.assign(d::NamedRings, rng, unit)
    push!(d.units, unit)
    return (arm = :intervention, intervention_time = 0.0)
end

@testset "EpiBranch ring allocation passes the id of the index case as the unit" begin
    design = NamedRings(Int[])
    outbreak = ModelSpec(
        BranchingProcess(Poisson(5.0), Exponential(10.0));
        attributes = [clinical_presentation(incubation_period = LogNormal(1.0, 0.4))],
        interventions = [
            ContactTracing(;
                probability = 1.0, delay = Exponential(1.0),
                eligibility = OnSymptomOnset(), action = FlagOnly(), depth = 1
            ),
        ]
    )
    model = add_design(outbreak, design, when -> RingVaccination(; leaky_efficacy = 0.7, dose_delay = when))
    state = simulate(model; max_cases = 100, rng = StableRNG(2))
    @test !isempty(design.units)
    @test allunique(design.units)
    @test all(id -> id in (ind.id for ind in state.individuals), design.units)
end

@testset "EpiBranch ring trial with tracing to depth two keeps one allocation per ring" begin
    design = RingTrial(; control_intervention_delay = 21.0)
    outbreak = ModelSpec(
        BranchingProcess(Poisson(20.0), Exponential(10.0));
        attributes = [
            clinical_presentation(incubation_period = LogNormal(1.0, 0.4));
            transmission_traits(susceptibility = 0.08)
        ],
        interventions = [
            ContactTracing(;
                probability = 1.0, delay = Exponential(1.0),
                eligibility = OnSymptomOnset(), action = FlagOnly(), depth = 2
            ),
        ]
    )
    model = add_design(outbreak, design, when -> RingVaccination(; leaky_efficacy = 0.7, dose_delay = when))
    state = simulate(model; max_cases = 400, rng = StableRNG(1))
    table = person_table(state, design)
    enrolled = table[.!ismissing.(table.arm), :]
    @test all(length(unique(g.arm)) == 1 for g in groupby(enrolled, :cluster))
    deeper = [
        ind for ind in state.individuals
            if is_traced(ind) && ind.state[:trace_origin] != ind.state[:traced_by]
    ]
    @test !isempty(deeper)
    @test all(ind -> only(table.cluster[table.id .== ind.id]) == ind.state[:trace_origin], deeper)
end

@testset "add_design rejects ring trials with tracing deeper than two" begin
    outbreak = ModelSpec(
        BranchingProcess(Poisson(5.0), Exponential(10.0));
        attributes = [clinical_presentation(incubation_period = LogNormal(1.0, 0.4))],
        interventions = [
            ContactTracing(;
                probability = 1.0, delay = Exponential(1.0),
                eligibility = OnSymptomOnset(), action = FlagOnly(), depth = 3
            ),
        ]
    )
    @test_throws ArgumentError add_design(
        outbreak, RingTrial(), when -> RingVaccination(; leaky_efficacy = 0.7, dose_delay = when)
    )
end

@testset "a ring trial raises an error for tracing deeper than two that add_design cannot see" begin
    tracing = ContactTracing(;
        probability = 1.0, delay = Exponential(1.0),
        eligibility = OnSymptomOnset(), action = FlagOnly(), depth = 3
    )
    attributes = [clinical_presentation(incubation_period = LogNormal(1.0, 0.4))]
    process = BranchingProcess(Poisson(5.0), Exponential(10.0))
    vaccination = when -> RingVaccination(; leaky_efficacy = 0.7, dose_delay = when)
    design = RingTrial()
    wrapped = ModelSpec(process; attributes, interventions = [Scheduled(tracing; start_time = 0.0)])
    built = ModelSpec(process; attributes)
    for model in (
            add_design(wrapped, design, vaccination),
            add_design(built, design, when -> [tracing, vaccination(when)]),
        )
        @test_throws ArgumentError person_table(simulate(model; max_cases = 300, rng = StableRNG(1)), design)
    end
end
