"""
    AbstractAllocationRule

Supertype of rules for the probability of allocating the next participants of
an [`AdaptiveTrial`](@ref) to the intervention arm. A new rule subtypes it and adds
a method of `InterventionStudies.allocation_probability(rule, rng, summary)`,
where `summary` holds `cases` and `person_time` of each arm so far as named
tuples `(intervention, control)`.
"""
abstract type AbstractAllocationRule end

"""
    FixedAllocation(probability = 0.5)

Allocation to the intervention arm with a fixed probability, whatever the data.
"""
struct FixedAllocation <: AbstractAllocationRule
    probability::Float64
    function FixedAllocation(probability::Real = 0.5)
        0 < probability < 1 ||
            throw(ArgumentError("probability must be between 0 and 1"))
        return new(probability)
    end
end

allocation_probability(rule::FixedAllocation, rng, summary) = rule.probability

"""
    ThompsonAllocation(; exponent = 0.5, bounds = (0.1, 0.9), draws = 2000)

Response-adaptive allocation by Thompson sampling. The rate of cases in each
arm has a gamma posterior (shape one plus the cases, rate one plus the
person-time), and the probability of allocating to the intervention arm is
`q^c / (q^c + (1 - q)^c)`, with `q` the posterior probability that the
intervention arm has the lower rate and `c` the `exponent`, kept within `bounds`.
`q` is estimated from `draws` posterior draws.
"""
struct ThompsonAllocation <: AbstractAllocationRule
    exponent::Float64
    bounds::Tuple{Float64, Float64}
    draws::Int
end

ThompsonAllocation(; exponent::Real = 0.5, bounds = (0.1, 0.9), draws::Integer = 2000) =
    ThompsonAllocation(exponent, (float(bounds[1]), float(bounds[2])), draws)

function allocation_probability(rule::ThompsonAllocation, rng, summary)
    posterior(arm) = Gamma(1 + summary.cases[arm], 1 / (1 + summary.person_time[arm]))
    treated = rand(rng, posterior(:intervention), rule.draws)
    control = rand(rng, posterior(:control), rule.draws)
    q = mean(treated .< control)
    p = q^rule.exponent / (q^rule.exponent + (1 - q)^rule.exponent)
    return clamp(p, rule.bounds...)
end

"""
    AdaptiveTrial(; rule = FixedAllocation(), interval = 7, enrolment_rate,
                  enrolment_end, count_from = 0)

An individually randomised trial with continuous enrolment, `enrolment_rate`
participants a day (Poisson) until day `enrolment_end`, each receiving the
intervention on enrolment. The probability of allocation to the intervention arm is set by `rule`
and updated every `interval` days from the cases and person-time so far.
Cases in the first `count_from` days after enrolment, while the intervention takes
effect, are not counted, and those people are not followed further.
Simulate with [`simulate_trial`](@ref).
"""
struct AdaptiveTrial{R <: AbstractAllocationRule} <: AbstractDesign
    rule::R
    interval::Int
    enrolment_rate::Float64
    enrolment_end::Int
    count_from::Int
end

function AdaptiveTrial(;
        rule::AbstractAllocationRule = FixedAllocation(), interval::Integer = 7,
        enrolment_rate::Real, enrolment_end::Integer, count_from::Integer = 0
    )
    interval >= 1 || throw(ArgumentError("interval must be at least 1"))
    enrolment_rate > 0 || throw(ArgumentError("enrolment_rate must be positive"))
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    return AdaptiveTrial(rule, interval, float(enrolment_rate), enrolment_end, count_from)
end

"""
    simulate_trial(rng, hazard, design::AdaptiveTrial; efficacy,
                   end_of_follow_up)
    simulate_trial(rng, model, design::AdaptiveTrial, intervention;
                   end_of_follow_up, kwargs...)

Simulate an [`AdaptiveTrial`](@ref) in daily steps under an external force of
infection: participants are too few to change the epidemic, and a participant in
the control arm is infected on day `t` with probability `1 - exp(-h)`, with
`h` the hazard on that day. `hazard` is a function of the day or a vector of
daily hazards from day 0, such as [`infection_hazard`](@ref) gives for a
simulated outbreak, with no infection after its last day.
The intervention multiplies the daily hazard by `1 - efficacy`, as a leaky
vaccine does.

Returns a named tuple. Its `data` are the trial data on calendar time, one row
per participant, with the columns `arm`, `entry` (the day from which the
participant's cases count), `time` (the day of their case or the end of
follow-up), `event` and `enrolment`, for `CoxHazardRatio(entry = :entry)` or
[`arm_counts`](@ref) with `outcome = :event`. Its `allocation` holds the
probability of allocation to the intervention arm in force on each day from day 0.

Analyses that pool participants enrolled at different times, such as the
ratio of attack rates, compare arms enrolled under different hazards when the
allocation changes as incidence changes, and can find an effect where there
is none. An analysis on calendar time, such as the Cox model, compares the
arms at the same hazard.

The second method runs the trial inside a simulated outbreak, for a simulator
that defines it, as the EpiBranch.jl extension does for a `ModelSpec`. The
outbreak stops at each update of the allocation. The participants of the days
until the next update are enrolled from people not yet infected. Those
allocated to the intervention arm receive `intervention` on the day of their
enrolment. The trial can therefore change the outbreak it runs in.
`intervention` builds the intervention from a `(rng, individual)` callable that
gives the time at which each person receives it, as for
[`add_design`](@ref). The other keywords go to the simulator, such as
`n_initial`. The result also holds the `state` of the simulation.
"""
function simulate_trial(
        rng::AbstractRNG, hazard, design::AdaptiveTrial; efficacy::Real,
        end_of_follow_up::Integer
    )
    end_of_follow_up > design.enrolment_end || throw(
        ArgumentError("end_of_follow_up must be after enrolment ends")
    )
    treated = Bool[]
    enrolment = Int[]
    case_day = Int[]
    p = allocation_probability(design.rule, rng, _empty_summary())
    allocation = Float64[]
    for day in 0:end_of_follow_up
        if day > 0 && day % design.interval == 0 && day < design.enrolment_end
            p = allocation_probability(
                design.rule, rng, _summary(treated, enrolment, case_day, day, design.count_from)
            )
        end
        push!(allocation, p)
        if day < design.enrolment_end
            for _ in 1:rand(rng, Poisson(design.enrolment_rate))
                push!(treated, rand(rng) < p)
                push!(enrolment, day)
                push!(case_day, typemax(Int))
            end
        end
        h = _hazard_on(hazard, day)
        for i in eachindex(treated)
            (case_day[i] == typemax(Int) && enrolment[i] < day) || continue
            rate = treated[i] ? (1 - efficacy) * h : h
            rand(rng) < -expm1(-rate) && (case_day[i] = day)
        end
    end
    keep = [case_day[i] > enrolment[i] + design.count_from for i in eachindex(treated)]
    entry = enrolment .+ design.count_from
    data = DataFrame(
        arm = ifelse.(treated, "intervention", "control"),
        entry = float.(entry),
        time = float.(min.(case_day, end_of_follow_up)),
        event = case_day .<= end_of_follow_up,
        enrolment = enrolment,
    )[keep, :]
    return (data = data, allocation = allocation)
end

_empty_summary() = (cases = (intervention = 0, control = 0), person_time = (intervention = 0.0, control = 0.0))

function _summary(treated, enrolment, case_day, day, count_from)
    cases = Dict(true => 0, false => 0)
    time = Dict(true => 0.0, false => 0.0)
    for i in eachindex(treated)
        start = enrolment[i] + count_from
        stop = min(case_day[i], day)
        stop > start || continue
        time[treated[i]] += stop - start
        cases[treated[i]] += case_day[i] <= day
    end
    return (
        cases = (intervention = cases[true], control = cases[false]),
        person_time = (intervention = time[true], control = time[false]),
    )
end

"""
    infection_hazard(table; event_time = :event_time, exclude = nothing)

The daily hazard of infection in a simulated population, from a study table
with one row per person (see [`person_table`](@ref)). The hazard on day `d`,
from time `d` to `d + 1`, is `-log(1 - p)`, with `p` the share of people
uninfected at time `d` who are infected by time `d + 1`. `event_time` names the
column with the infection time of each person, `missing` or `NaN` for people
never infected, and rows whose `exclude` column is `true` are left out.

Returns a vector whose element `d + 1` is the hazard on day `d`, for the
`hazard` of [`simulate_trial`](@ref). A trial simulated against it takes its
participants to be too few to change the course of the outbreak.
"""
function infection_hazard(table; event_time::Symbol = :event_time, exclude::Union{Nothing, Symbol} = nothing)
    times = Float64[]
    never = 0
    for row in Tables.rows(table)
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        t = Tables.getcolumn(row, event_time)
        if ismissing(t) || isnan(t)
            never += 1
        else
            t >= 0 || throw(ArgumentError("infection times must not be negative"))
            push!(times, t)
        end
    end
    last_day = isempty(times) ? 0 : floor(Int, maximum(times))
    cases = zeros(Int, last_day + 1)
    for t in times
        cases[floor(Int, t) + 1] += 1
    end
    at_risk = length(times) + never
    hazard = zeros(last_day + 1)
    for d in eachindex(cases)
        hazard[d] = at_risk == 0 ? 0.0 : -log1p(-cases[d] / at_risk)
        at_risk -= cases[d]
    end
    return hazard
end

_hazard_on(hazard::AbstractVector, day) = day < length(hazard) ? hazard[day + 1] : 0.0
_hazard_on(hazard, day) = hazard(day)
