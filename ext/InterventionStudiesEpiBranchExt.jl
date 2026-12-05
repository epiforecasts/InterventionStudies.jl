module InterventionStudiesEpiBranchExt

using EpiBranch: EpiBranch, ModelSpec, MassVaccination, SimulationState, individuals,
    is_infected, group_attribute
using InterventionStudies: InterventionStudies, IndividuallyRandomised, ClusterRandomised

function InterventionStudies.add_design(
        model::ModelSpec, design::IndividuallyRandomised; vaccine...
    )
    randomise = (rng, ind) ->
    (ind.state[:arm] = rand(rng) < design.allocation ? :vaccine : :control)
    vaccinate = MassVaccination(;
        vaccine...,
        eligibility_time = (rng, ind) -> ind.state[:arm] == :vaccine ?
            design.vaccination_time : design.control_vaccination_time
    )
    return _compose(model, [randomise], vaccinate)
end

function InterventionStudies.add_design(
        model::ModelSpec, design::ClusterRandomised; vaccine...
    )
    # group_attribute holds numbers only, so the cluster's arm is drawn as an
    # indicator and turned into the arm by the next attribute.
    draw = group_attribute(
        :vaccine_cluster; group_key = design.cluster,
        value = (rng, ind) -> float(rand(rng) < design.allocation)
    )
    assign = (rng, ind) -> begin
        ind.state[:arm] = ind.state[:vaccine_cluster] == 1 ? :vaccine : :control
        ind.state[:eligible] = rand(rng) < design.coverage
    end
    vaccinate = MassVaccination(;
        vaccine...,
        eligibility_time = (rng, ind) -> !ind.state[:eligible] ? Inf :
            ind.state[:arm] == :vaccine ? design.vaccination_time :
            design.control_vaccination_time
    )
    return _compose(model, [draw, assign], vaccinate)
end

_compose(model, attributes, vaccinate) = ModelSpec(
    model;
    attributes = [EpiBranch.attributes(model); attributes],
    interventions = [EpiBranch.interventions(model); vaccinate]
)

# Reads each person from the simulation rather than the line list, so event
# times stay continuous instead of being rounded to dates.
function InterventionStudies.trial_data(
        state::SimulationState, design::IndividuallyRandomised;
        event::Symbol = :infection, kwargs...
    )
    people = _participants(state)
    return InterventionStudies.trial_data(
        _person_table(people, event), design;
        event_time = :event_time, exclude = :index, kwargs...
    )
end

function InterventionStudies.trial_data(
        state::SimulationState, design::ClusterRandomised;
        event::Symbol = :infection, kwargs...
    )
    people = _participants(state)
    table = (;
        _person_table(people, event)...,
        cluster = [ind.state[design.cluster] for ind in people],
        eligible = [ind.state[:eligible] for ind in people],
    )
    return InterventionStudies.trial_data(
        table, design; cluster = :cluster, eligible = :eligible,
        event_time = :event_time, exclude = :index, kwargs...
    )
end

_participants(state) = filter(ind -> haskey(ind.state, :arm), individuals(state))

_person_table(people, event) = (
    arm = [String(ind.state[:arm]) for ind in people],
    event_time = [_event_time(ind, event) for ind in people],
    index = [get(ind.state, :index, false) === true for ind in people],
)

function _event_time(ind, event::Symbol)
    is_infected(ind) || return NaN
    event === :infection && return float(ind.infection_time)
    t = get(ind.state, Symbol(event, :_time), NaN)
    return t isa Real ? float(t) : NaN
end

end
