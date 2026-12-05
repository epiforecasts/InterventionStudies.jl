module InterventionStudiesEpiBranchExt

using EpiBranch: EpiBranch, AbstractIntervention, ModelSpec, SimulationState,
    individuals, is_infected, group_attribute
using DataFrames: DataFrame
using InterventionStudies: InterventionStudies, IndividuallyRandomised, ClusterRandomised,
    SteppedWedge, crossover_time

function InterventionStudies.add_design(
        model::ModelSpec, design::IndividuallyRandomised, intervention
    )
    randomise = (rng, ind) -> begin
        arm = rand(rng) < design.allocation ? :intervention : :control
        ind.state[:arm] = arm
        ind.state[:intervention_time] = arm === :intervention ?
            design.intervention_time : design.control_intervention_time
    end
    return _compose(model, [randomise], intervention)
end

function InterventionStudies.add_design(
        model::ModelSpec, design::ClusterRandomised, intervention
    )
    # group_attribute holds numbers only, so the cluster's arm is drawn as an
    # indicator and turned into the arm by the next attribute.
    draw = group_attribute(
        :intervention_cluster; group_key = design.cluster,
        value = (rng, ind) -> float(rand(rng) < design.allocation)
    )
    assign = (rng, ind) -> begin
        arm = ind.state[:intervention_cluster] == 1 ? :intervention : :control
        eligible = rand(rng) < design.coverage
        ind.state[:arm] = arm
        ind.state[:eligible] = eligible
        ind.state[:intervention_time] = !eligible ? Inf :
            arm === :intervention ? design.intervention_time :
            design.control_intervention_time
    end
    return _compose(model, [draw, assign], intervention)
end

function InterventionStudies.add_design(
        model::ModelSpec, design::SteppedWedge, intervention
    )
    draw = group_attribute(
        :crossover_step; group_key = design.cluster,
        value = (rng, ind) -> float(rand(rng, 1:design.steps))
    )
    assign = (rng, ind) -> begin
        t = crossover_time(design, Int(ind.state[:crossover_step]))
        ind.state[:crossover_time] = t
        ind.state[:intervention_time] = t
    end
    return _compose(model, [draw, assign], intervention)
end

_intervention_time(rng, ind) = ind.state[:intervention_time]

_interventions(iv::AbstractIntervention) = [iv]
_interventions(ivs::AbstractVector{<:AbstractIntervention}) = ivs
_interventions(build) = _interventions(build(_intervention_time))

_compose(model, attributes, intervention) = ModelSpec(
    model;
    attributes = [EpiBranch.attributes(model); attributes],
    interventions = [EpiBranch.interventions(model); _interventions(intervention)]
)

function InterventionStudies.person_table(
        state::SimulationState; event::Symbol = :infection, columns = ()
    )
    people = individuals(state)
    table = DataFrame(
        id = [ind.id for ind in people],
        arm = [haskey(ind.state, :arm) ? String(ind.state[:arm]) : missing for ind in people],
        vaccinated = [get(ind.state, :vaccinated, false) === true for ind in people],
        index = [get(ind.state, :index, false) === true for ind in people],
        event_time = [_event_time(ind, event) for ind in people],
    )
    for key in columns
        table[!, key] = [get(ind.state, key, missing) for ind in people]
    end
    return table
end

function InterventionStudies.trial_data(
        state::SimulationState, design::IndividuallyRandomised;
        event::Symbol = :infection, kwargs...
    )
    return InterventionStudies.trial_data(
        InterventionStudies.person_table(state; event), design;
        event_time = :event_time, exclude = :index, kwargs...
    )
end

function InterventionStudies.trial_data(
        state::SimulationState, design::ClusterRandomised;
        event::Symbol = :infection, kwargs...
    )
    table = InterventionStudies.person_table(state; event)
    people = individuals(state)
    table.cluster = [get(ind.state, design.cluster, missing) for ind in people]
    table.eligible = [get(ind.state, :eligible, false) for ind in people]
    return InterventionStudies.trial_data(
        table, design; cluster = :cluster, eligible = :eligible,
        event_time = :event_time, exclude = :index, kwargs...
    )
end

function InterventionStudies.trial_data(
        state::SimulationState, design::SteppedWedge; event::Symbol = :infection, kwargs...
    )
    table = InterventionStudies.person_table(
        state; event, columns = (design.cluster, :crossover_time)
    )
    return InterventionStudies.trial_data(
        table, design; event_time = :event_time, exclude = :index, kwargs...
    )
end

function _event_time(ind, event::Symbol)
    is_infected(ind) || return NaN
    event === :infection && return float(ind.infection_time)
    t = get(ind.state, Symbol(event, :_time), NaN)
    return t isa Real ? float(t) : NaN
end

end
