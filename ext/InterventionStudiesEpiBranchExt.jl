module InterventionStudiesEpiBranchExt

using EpiBranch: EpiBranch, ModelSpec, MassVaccination, SimulationState, individuals,
    is_infected
using InterventionStudies: InterventionStudies, IndividuallyRandomised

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
    return ModelSpec(
        model;
        attributes = [EpiBranch.attributes(model); randomise],
        interventions = [EpiBranch.interventions(model); vaccinate]
    )
end

# Reads each person from the simulation rather than the line list, so event
# times stay continuous instead of being rounded to dates.
function InterventionStudies.trial_data(
        state::SimulationState, design::IndividuallyRandomised;
        event::Symbol = :infection, kwargs...
    )
    people = filter(ind -> haskey(ind.state, :arm), individuals(state))
    table = (
        arm = [String(ind.state[:arm]) for ind in people],
        event_time = [_event_time(ind, event) for ind in people],
        index = [get(ind.state, :index, false) === true for ind in people],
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
