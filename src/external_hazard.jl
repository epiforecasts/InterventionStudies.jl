"""
    AbstractHazardEffect

Supertype of the effects of an intervention on the hazard of infection of the
people who receive it, in an [`ExternalHazard`](@ref) population. A new effect
subtypes it and adds a method of [`relative_hazard`](@ref).
"""
abstract type AbstractHazardEffect end

"""
    relative_hazard(effect, rng) -> Real

Draw the factor by which an intervention with `effect` multiplies the hazard
of infection of one person from the time they receive it. Every
[`AbstractHazardEffect`](@ref) defines this method.
"""
function relative_hazard end

"""
    LeakyEffect(efficacy)

A leaky intervention: it multiplies the hazard of infection of everyone who
receives it by `1 - efficacy`.
"""
struct LeakyEffect <: AbstractHazardEffect
    efficacy::Float64
    function LeakyEffect(efficacy::Real)
        0 <= efficacy <= 1 || throw(ArgumentError("efficacy must be between 0 and 1"))
        return new(efficacy)
    end
end

relative_hazard(e::LeakyEffect, rng::AbstractRNG) = 1 - e.efficacy

"""
    AllOrNothingEffect(efficacy)

An all-or-nothing intervention: it protects a share `efficacy` of the people
who receive it completely and leaves the others unprotected.
"""
struct AllOrNothingEffect <: AbstractHazardEffect
    efficacy::Float64
    function AllOrNothingEffect(efficacy::Real)
        0 <= efficacy <= 1 || throw(ArgumentError("efficacy must be between 0 and 1"))
        return new(efficacy)
    end
end

relative_hazard(e::AllOrNothingEffect, rng::AbstractRNG) = rand(rng) < e.efficacy ? 0.0 : 1.0

"""
    LeakyOrNothingEffect(efficacy, responding)

A leaky-or-nothing intervention: a share `responding` of the people who receive
it respond, and their hazard of infection is multiplied by `1 - efficacy`. The
others are left unprotected. With `responding = 1` it is a
[`LeakyEffect`](@ref), and with `efficacy = 1` an
[`AllOrNothingEffect`](@ref) of efficacy `responding`.

Lewnard et al. (2018) write `φ` for `responding` and `θ` for `1 - efficacy`.
Before anyone is infected, the intervention lowers the mean hazard of the
people who receive it by `responding * efficacy`.
"""
struct LeakyOrNothingEffect <: AbstractHazardEffect
    efficacy::Float64
    responding::Float64
    function LeakyOrNothingEffect(efficacy::Real, responding::Real)
        0 <= efficacy <= 1 || throw(ArgumentError("efficacy must be between 0 and 1"))
        0 <= responding <= 1 || throw(ArgumentError("responding must be between 0 and 1"))
        return new(efficacy, responding)
    end
end

relative_hazard(e::LeakyOrNothingEffect, rng::AbstractRNG) =
    rand(rng) < e.responding ? 1 - e.efficacy : 1.0

"""
    ExternalHazard(hazard; population_size)

A population of `population_size` people infected from outside at a given
hazard, with no transmission among them: the people in a study are too few to
change the epidemic around them. `hazard` holds the hazard of infection of each
day from day 0, element `d + 1` for the day from time `d` to `d + 1`, with no
infection after the last day. It can be [`infection_hazard`](@ref) of a
simulated outbreak, or the force of infection of a deterministic model
integrated over each day.

Everyone is uninfected and starts follow-up at time 0. For a cohort enrolled on
day `d` of an epidemic, pass `hazard[(d + 1):end]`. A hazard of `Inf` infects
everyone still uninfected on that day, as [`infection_hazard`](@ref) gives for a
day on which everyone left at risk is infected.

Run a study in the population with [`simulate_trial`](@ref).
"""
struct ExternalHazard
    # Element `d + 1` is the cumulative hazard at time `d`.
    cumulative::Vector{Float64}
    population_size::Int
    function ExternalHazard(hazard::AbstractVector{<:Real}; population_size::Integer)
        all(h -> !isnan(h) && h >= 0, hazard) ||
            throw(ArgumentError("hazard must be a number and not negative"))
        population_size >= 1 || throw(ArgumentError("population_size must be at least 1"))
        return new(cumsum([0.0; hazard]), population_size)
    end
end

"""
    simulate_trial(rng, model::ExternalHazard, design, intervention::AbstractHazardEffect)

Simulate a study of `design` in the population of `model`. Each person is
allocated as [`add_design`](@ref) describes, and from their intervention time
the hazard of each person who receives the intervention is multiplied by
[`relative_hazard`](@ref) of `intervention`, drawn once for the person.
Designs allocated by [`Individuals`](@ref) are supported.

Returns the study table, with one row per person and the columns `id`,
`index` (`false` for everyone, as no one starts an outbreak), `event_time` (the infection
time, `NaN` for people not infected), `vaccinated` (whether the person
receives the intervention), `arm`, `intervention_time` and `eligible`, as for
[`person_table`](@ref). Analyse it with [`trial_data`](@ref).
"""
function simulate_trial(
        rng::AbstractRNG, model::ExternalHazard, design::AbstractDesign,
        intervention::AbstractHazardEffect
    )
    unit = allocation_unit(design)
    unit isa Individuals ||
        throw(ArgumentError("ExternalHazard does not support $(typeof(unit))"))
    n = model.population_size
    arm = Vector{String}(undef, n)
    intervention_time = Vector{Float64}(undef, n)
    eligible = Vector{Bool}(undef, n)
    event_time = Vector{Float64}(undef, n)
    for i in 1:n
        allocation = assign(design, rng)
        eligible[i] = receives_intervention(design, allocation, rng)
        arm[i] = String(allocation.arm)
        intervention_time[i] = eligible[i] ? Float64(allocation.intervention_time) : Inf
        r = isfinite(intervention_time[i]) ? relative_hazard(intervention, rng) : 1.0
        event_time[i] = _infection_time(model.cumulative, intervention_time[i], r, randexp(rng))
    end
    return DataFrame(
        id = collect(1:n), index = falses(n), event_time = event_time,
        vaccinated = isfinite.(intervention_time), arm = arm,
        intervention_time = intervention_time, eligible = eligible,
    )
end

# The time at which the cumulative hazard reaches `spent`, a unit exponential
# draw, when the hazard is multiplied by `r` from time `switch`.
function _infection_time(cumulative, switch, r, spent)
    at_switch = _cumulative_at(cumulative, switch)
    spent <= at_switch && return _time_at(cumulative, spent)
    r > 0 || return NaN
    return _time_at(cumulative, at_switch + (spent - at_switch) / r)
end

function _cumulative_at(cumulative, t)
    t <= 0 && return 0.0
    t >= length(cumulative) - 1 && return cumulative[end]
    day = floor(Int, t)
    at_start = cumulative[day + 1]
    # Avoids `0 * Inf` and `Inf - Inf` on and after a day of infinite hazard.
    (t == day || isinf(at_start)) && return at_start
    return at_start + (t - day) * (cumulative[day + 2] - at_start)
end

function _time_at(cumulative, target)
    target > cumulative[end] && return NaN
    k = searchsortedfirst(cumulative, target)
    k == 1 && return 0.0
    return k - 2 + (target - cumulative[k - 1]) / (cumulative[k] - cumulative[k - 1])
end
