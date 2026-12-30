module InterventionStudiesEpiBranchExt

using EpiBranch: EpiBranch, AbstractIntervention, ModelSpec, SimulationState,
    individuals, infection_aborted_time, is_infected, is_traced, is_vaccinated,
    group_attribute, outcome_time, realise!, simulate
using DataFrames: DataFrame
using Distributions: Poisson
using Random: AbstractRNG
using InterventionStudies: InterventionStudies, AbstractDesign, AbstractUnit,
    Individuals, Clusters, Rings, AdaptiveTrial, allocation_unit, assign,
    receives_intervention, allocation_probability

function InterventionStudies.add_design(model::ModelSpec, design::AbstractDesign, intervention)
    unit = allocation_unit(design)
    _check_unit(unit, model, intervention)
    attributes, allocation = _allocation(unit, design)
    added = _interventions(intervention, _intervention_time(unit))
    labels = Tuple(unique(EpiBranch.dose_label(iv) for iv in [EpiBranch.interventions(model); added] if iv isa EpiBranch.AbstractVaccination))
    return ModelSpec(
        model;
        attributes = [
            EpiBranch.attributes(model);
            (rng, ind) -> (ind.state[:design] = design; ind.state[:dose_labels] = labels; nothing);
            attributes
        ],
        interventions = [EpiBranch.interventions(model); allocation; added]
    )
end

_check_unit(::AbstractUnit, model, intervention) = nothing
function _check_unit(::Rings, model, intervention)
    if intervention isa AbstractIntervention || intervention isa AbstractVector
        throw(ArgumentError("a ring design needs an intervention built from the intervention time, `when -> ...`"))
    end
    for iv in EpiBranch.interventions(model)
        iv isa EpiBranch.ContactTracing && iv.depth > _RING_DEPTH && throw(
            ArgumentError("ring trials support tracing to depth $_RING_DEPTH at most, got depth $(iv.depth)")
        )
    end
    return nothing
end

_interventions(iv::AbstractIntervention, when) = AbstractIntervention[iv]
_interventions(ivs::AbstractVector{<:AbstractIntervention}, when) = ivs
_interventions(build, when) = _interventions(build(when), when)

function _record!(ind, design, allocation, rng)
    eligible = receives_intervention(design, allocation, EpiBranch.stream(rng, ind.id, :eligibility))
    ind.state[:arm] = allocation.arm
    ind.state[:eligible] = eligible
    ind.state[:intervention_time] = eligible ? Float64(allocation.intervention_time) : Inf
    return nothing
end

function _allocation(unit::AbstractUnit, design)
    throw(ArgumentError("unsupported allocation unit $(typeof(unit)); supported: Individuals, Clusters, Rings"))
end

# Each person draws their own allocation as they are created. Under
# `EpiBranch.CommonRandomNumbers` the draws of each person come from a stream
# of their own.
function _allocation(::Individuals, design)
    allocate = (rng, ind) -> _record!(
        ind, design, assign(design, EpiBranch.stream(rng, ind.id, :allocation), ind.id), rng
    )
    return Any[allocate], AbstractIntervention[]
end

# Every member of a cluster shares the allocation drawn for the cluster.
function _allocation(unit::Clusters, design)
    shared = group_attribute(
        :_cluster_allocation; group_key = unit.key,
        value = (rng, ind) -> assign(design, rng, ind.state[unit.key])
    )
    allocate = (rng, ind) -> begin
        _record!(ind, design, ind.state[:_cluster_allocation], rng)
        ind.state[:cluster] = ind.state[unit.key]
    end
    return Any[shared, allocate], AbstractIntervention[]
end

# Rings form during tracing. Their allocation is drawn by an intervention that
# sees the contacts of each case as the case settles, before anyone is traced.
function _allocation(::Rings, design)
    return Any[], AbstractIntervention[_RingAllocation(design)]
end

_intervention_time(::AbstractUnit) = (rng, ind) -> ind.state[:intervention_time]
_intervention_time(::Rings) = (rng, ind) -> begin
    ring = _ring_allocation(ind)
    ring === nothing || !ring.eligible ? Inf : Float64(ring.allocation.intervention_time)
end

# Each case draws the allocation of the ring it would start if detected and
# passes it to its contacts, with the allocations of the rings it belongs to.
# Tracing at depth two reaches contacts of contacts, so each person keeps the
# allocations of the rings of their infector and of the infector of their
# infector. They are enrolled in the ring of the case whose detection started
# the walk, `:trace_origin`, which is one of these. Whether they would receive
# the intervention in each ring is drawn at the same time.
struct _RingAllocation{D} <: AbstractIntervention
    design::D
end

const _RING_DEPTH = 2

function EpiBranch.trace_contacts!(r::_RingAllocation, state, infector, contacts)
    # The rings the infector passes on: its own first, then those it belongs to.
    rings = get!(() -> Pair{Int, Any}[], infector.state, :rings_passed)
    if isempty(rings) || first(rings[1]) != infector.id
        rng = EpiBranch.stream(state.rng, infector.id, :ring_allocation)
        pushfirst!(rings, infector.id => assign(r.design, rng, infector.id))
        for (ring, member) in get(infector.state, :ring_allocations, ())
            length(rings) < _RING_DEPTH || break
            any(q -> first(q) == ring, rings) || push!(rings, ring => member.allocation)
        end
    end
    for contact in contacts
        memberships = get!(() -> Pair{Int, Any}[], contact.state, :ring_allocations)
        for (ring, allocation) in rings
            any(q -> first(q) == ring, memberships) && continue
            rng = EpiBranch.stream(state.rng, contact.id, :ring_eligibility)
            eligible = receives_intervention(r.design, allocation, rng)
            push!(memberships, ring => (; allocation, eligible))
        end
    end
    return nothing
end

# The allocation of the ring that enrolled `ind`, and whether they receive the
# intervention in it, or `nothing` if no ring enrolled them.
function _ring_allocation(ind)
    is_traced(ind) || return nothing
    ring = ind.state[:trace_origin]
    for (id, membership) in get(ind.state, :ring_allocations, ())
        id == ring && return membership
    end
    throw(
        ArgumentError(
            "person $(ind.id) was traced without belonging to the ring that traced them; " *
                "ring trials support tracing to depth $_RING_DEPTH at most"
        )
    )
end

function InterventionStudies.person_table(
        state::SimulationState, design = nothing; event::Symbol = :infection,
        columns = ()
    )
    # A network model creates a person only once the outbreak reaches them.
    # The study table has a row for everyone, with their allocation. They are
    # created in `state` itself, where a copy would give them allocations that
    # the run, once continued, draws differently.
    people = individuals(realise!(state))
    _check_event(state, people, event)
    table = DataFrame(
        id = [ind.id for ind in people],
        index = [_is_index(ind) for ind in people],
        event_time = [_event_time(ind, event) for ind in people],
        vaccinated = [any(l -> is_vaccinated(ind; dose_label = l), get(ind.state, :dose_labels, (:default,))) for ind in people],
        infection_time = [is_infected(ind) ? float(ind.infection_time) : NaN for ind in people],
        recovery_time = [_infection_end(ind) for ind in people],
    )
    design === nothing || _check_design(people, design)
    design === nothing || _allocation_columns!(table, people, allocation_unit(design))
    for key in columns
        # A column the table already has is kept as built.
        hasproperty(table, key) && continue
        table[!, key] = [get(ind.state, key, missing) for ind in people]
    end
    return table
end

function _check_design(people, design)
    isempty(people) && return nothing
    recorded = get(first(people).state, :design, nothing)
    recorded === nothing && throw(
        ArgumentError("the simulation has no design; build the model with add_design")
    )
    recorded == design || throw(
        ArgumentError("design is $design but the simulation was built with $recorded")
    )
    return nothing
end

_is_index(ind) = get(ind.state, :index, false) === true &&
    get(ind.state, :infection_route, nothing) !== :external

function _allocation_columns!(table, people, ::Individuals)
    table.arm = [String(ind.state[:arm]) for ind in people]
    table.intervention_time = [Float64(ind.state[:intervention_time]) for ind in people]
    table.eligible = [ind.state[:eligible] for ind in people]
    return table
end

function _allocation_columns!(table, people, ::Clusters)
    _allocation_columns!(table, people, Individuals())
    table.cluster = [ind.state[:cluster] for ind in people]
    return table
end

function _allocation_columns!(table, people, ::Rings)
    rings = [_ring_allocation(ind) for ind in people]
    enrolled = rings .!== nothing
    enrolment = [e ? Float64(ind.state[:trace_time]) : NaN for (ind, e) in zip(people, enrolled)]
    table.arm = [r === nothing ? missing : String(r.allocation.arm) for r in rings]
    table.eligible = [r !== nothing && r.eligible for r in rings]
    table.intervention_time = [
        r === nothing || !r.eligible ? Inf : t + r.allocation.intervention_time
            for (r, t) in zip(rings, enrolment)
    ]
    table.cluster = [e ? ind.state[:trace_origin] : missing for (ind, e) in zip(people, enrolled)]
    table.enrolment_time = enrolment
    return table
end

function _checked_probability(rule, rng, summary)
    p = allocation_probability(rule, rng, summary)
    (p isa Real && 0 <= p <= 1) || throw(
        ArgumentError("allocation_probability of $(typeof(rule)) must be between 0 and 1, got $p")
    )
    return p
end

function InterventionStudies.simulate_trial(
        rng::AbstractRNG, model::ModelSpec, design::AdaptiveTrial, intervention;
        end_of_follow_up::Real, event::Symbol = :infection, kwargs...
    )
    intervention isa Union{AbstractIntervention, AbstractVector{<:AbstractIntervention}} && throw(
        ArgumentError(
            "an adaptive trial needs a builder `when -> intervention`; got $(typeof(intervention))"
        )
    )
    end_of_follow_up > design.enrolment_end || throw(
        ArgumentError("end_of_follow_up must be after enrolment ends")
    )
    state = realise!(simulate(model; max_time = 0.0, rng, kwargs...))
    current = model
    participants = Dict{Int, Tuple{Bool, Float64}}()
    allocation = Float64[]
    p = _checked_probability(design.rule, rng, InterventionStudies.adaptive_summary(Bool[], Float64[], Float64[], 0, design))
    for look in 0:design.interval:(design.enrolment_end - 1)
        if look > 0
            p = _checked_probability(
                design.rule, rng, _summary(state, participants, look, design, event)
            )
        end
        append!(allocation, fill(p, min(design.interval, design.enrolment_end - look)))
        doses = _enrol!(participants, state, rng, design, p, look)
        # Interventions already act on everyone, so add only the doses of this look.
        current = ModelSpec(
            model; interventions = [
                EpiBranch.interventions(model);
                _interventions(intervention, (rng, ind) -> get(doses, ind.id, Inf))
            ]
        )
        next = min(look + design.interval, design.enrolment_end)
        simulate(current, state; max_time = float(next))
    end
    simulate(current, state; max_time = float(end_of_follow_up))
    _check_event(state, individuals(state), event)
    append!(allocation, fill(p, floor(Int, end_of_follow_up) + 1 - length(allocation)))
    return (
        data = _adaptive_data(state, participants, design, event, end_of_follow_up),
        allocation = allocation, state = state,
    )
end

# Enrols the participants of the days from `look` until the next look among
# people not yet infected or enrolled. The result gives the time at which each
# new participant in the intervention arm receives the intervention.
function _enrol!(participants, state, rng, design, p, look)
    available = [
        ind.id for ind in individuals(state)
            if !is_infected(ind) && !haskey(participants, ind.id)
    ]
    doses = Dict{Int, Float64}()
    for day in look:(min(look + design.interval, design.enrolment_end) - 1)
        for _ in 1:rand(rng, Poisson(design.enrolment_rate))
            isempty(available) && return doses
            id = popat!(available, rand(rng, eachindex(available)))
            treated = rand(rng) < p
            participants[id] = (treated, float(day))
            treated && (doses[id] = float(day))
        end
    end
    return doses
end

function _case_time(ind, event)
    t = _event_time(ind, event)
    return isnan(t) ? Inf : t
end

function _summary(state, participants, day, design, event)
    people = individuals(state)
    ids = collect(keys(participants))
    case = Dict(ind.id => _case_time(ind, event) for ind in people if haskey(participants, ind.id))
    return InterventionStudies.adaptive_summary(
        [participants[id][1] for id in ids], [participants[id][2] for id in ids],
        [case[id] for id in ids], day, design
    )
end

function _adaptive_data(state, participants, design, event, end_of_follow_up)
    arm, entry, time, event_seen, enrolment = String[], Float64[], Float64[], Bool[], Float64[]
    for ind in individuals(state)
        haskey(participants, ind.id) || continue
        treated, enrolled = participants[ind.id]
        case = _case_time(ind, event)
        # People with a case before their cases count were not at risk then.
        case > enrolled + design.count_from || continue
        stop = min(float(end_of_follow_up), enrolled + design.follow_up)
        stop > enrolled + design.count_from || continue
        push!(arm, treated ? "intervention" : "control")
        push!(entry, enrolled + design.count_from)
        push!(time, min(case, stop))
        push!(event_seen, case <= stop)
        push!(enrolment, enrolled)
    end
    return DataFrame(; arm, entry, time, event = event_seen, enrolment)
end

# EpiBranch has no list of the events that interventions record, and a person
# has such an event only after the intervention has acted on them. These
# events are accepted even when nobody has them yet.
const _INTERVENTION_EVENTS = (:vaccination, :immunity, :trace)

function _check_event(state, people, event::Symbol)
    event === :infection && return nothing
    available = Set{Symbol}(_INTERVENTION_EVENTS)
    for t in state.transitions
        hasproperty(t, :state) && push!(available, t.state)
    end
    for ind in people, key in keys(ind.state)
        name = String(key)
        # The package sets :intervention_time for every individual, so it is excluded from the events.
        name == "intervention_time" && continue
        endswith(name, "_time") && push!(available, Symbol(name[1:(end - 5)]))
    end
    event in available && return nothing
    throw(
        ArgumentError(
            "event :$event is not a step of the model; available events are " *
                join((":" * String(e) for e in sort!(collect(push!(available, :infection)))), ", ")
        )
    )
end

# A step the person never reaches, such as one an aborted infection undoes,
# keeps an infinite time: it is no event.
function _event_time(ind, event::Symbol)
    is_infected(ind) || return NaN
    event === :infection && return float(ind.infection_time)
    t = get(ind.state, Symbol(event, :_time), NaN)
    return t isa Real && isfinite(t) ? float(t) : NaN
end

# An infection ends with recovery or death, or when an intervention stops it:
# the abort undoes the steps after it, the outcome included.
function _infection_end(ind)
    is_infected(ind) || return NaN
    return float(min(outcome_time(ind), infection_aborted_time(ind)))
end

end
