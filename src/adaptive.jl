"""
    AbstractAllocationRule

Supertype of rules for the probability of allocating the next participants of
an [`AdaptiveTrial`](@ref) to the intervention arm. A new rule subtypes it and adds
a method of `InterventionStudies.allocation_probability(rule, rng, summary)`.
`summary` holds `cases`, `participants` and `person_time` of each arm so far
as named tuples `(intervention, control)`, and `day`, the day of the update.
`participants` counts the people whose cases count by that day. The counts
need not be whole numbers, since an analysis may weight people.
"""
abstract type AbstractAllocationRule end

"""
    allocation_probability(rule, rng, summary)

The probability of allocating the next participants to the intervention arm
under `rule`, given the `summary` of the trial so far that
[`AbstractAllocationRule`](@ref) describes. A simulator of an adaptive trial
calls it at each update of the allocation.
"""
function allocation_probability end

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
    return _tempered(q, rule.exponent, rule.bounds)
end

_tempered(q, exponent, bounds) = clamp(q^exponent / (q^exponent + (1 - q)^exponent), bounds...)

function _check_bounds(bounds)
    0 <= bounds[1] < bounds[2] <= 1 ||
        throw(ArgumentError("bounds must be increasing and between 0 and 1"))
    return (float(bounds[1]), float(bounds[2]))
end

# The share of participants of `arm` without a case, or `nothing` for an arm
# with no participants.
function _uninfected_share(summary, arm)
    n, cases = summary.participants[arm], summary.cases[arm]
    0 <= cases <= n || throw(ArgumentError("cases must be between 0 and the participants"))
    return n > 0 ? 1 - cases / n : nothing
end

"""
    RosenbergerAllocation(; bounds = (0.1, 0.9))

Response-adaptive allocation by the rule of Rosenberger et al. (2001) for a
binary outcome. With `p` the share of participants of an arm without a case so
far, the probability of allocating to the intervention arm is
`sqrt(p_intervention) / (sqrt(p_intervention) + sqrt(p_control))`, kept within
`bounds`. For a given power of the comparison of the two shares, this
allocation gives the fewest expected cases. The probability is 0.5 while an
arm has no participants or no participant of either arm is without a case.

Bounds of 0 and 1 let the rule close an arm for good: an arm in which every
participant so far is a case gets no further participants, and its share can
then never change.
"""
struct RosenbergerAllocation <: AbstractAllocationRule
    bounds::Tuple{Float64, Float64}
    RosenbergerAllocation(bounds::Tuple) = new(_check_bounds(bounds))
end

RosenbergerAllocation(; bounds = (0.1, 0.9)) = RosenbergerAllocation(bounds)

function allocation_probability(rule::RosenbergerAllocation, rng, summary)
    treated = _uninfected_share(summary, :intervention)
    control = _uninfected_share(summary, :control)
    (treated === nothing || control === nothing || treated + control == 0) && return 0.5
    return clamp(sqrt(treated) / (sqrt(treated) + sqrt(control)), rule.bounds...)
end

"""
    NeymanAllocation(; bounds = (0.1, 0.9))

Response-adaptive allocation by the Neyman rule for a binary outcome. With `p`
the share of participants of an arm without a case so far and
`s = sqrt(p * (1 - p))`, the probability of allocating to the intervention arm
is `s_intervention / (s_intervention + s_control)`, kept within `bounds`. For a
given number of participants, this allocation gives the difference between the
two shares its smallest variance. The probability is 0.5 while an arm has no
participants, or while everyone or no one in an arm has had a case.
"""
struct NeymanAllocation <: AbstractAllocationRule
    bounds::Tuple{Float64, Float64}
    NeymanAllocation(bounds::Tuple) = new(_check_bounds(bounds))
end

NeymanAllocation(; bounds = (0.1, 0.9)) = NeymanAllocation(bounds)

function allocation_probability(rule::NeymanAllocation, rng, summary)
    treated = _uninfected_share(summary, :intervention)
    control = _uninfected_share(summary, :control)
    (treated === nothing || control === nothing) && return 0.5
    s_treated = sqrt(treated * (1 - treated))
    s_control = sqrt(control * (1 - control))
    (s_treated == 0 || s_control == 0) && return 0.5
    return clamp(s_treated / (s_treated + s_control), rule.bounds...)
end

"""
    BinaryThompsonAllocation(; exponent = 1.0, bounds = (0.1, 0.9), draws = 2000)

Response-adaptive allocation by Thompson sampling for a binary outcome (Thall
and Wathen 2007). The probability that a participant of an arm has no case has
a beta posterior from a uniform prior: `Beta(1 + n - cases, 1 + cases)`, with
`n` the participants of the arm. The probability of allocating to the
intervention arm is `q^c / (q^c + (1 - q)^c)`, with `q` the posterior
probability that the intervention arm has the higher probability of no case
and `c` the `exponent`, kept within `bounds`. `q` is estimated from `draws`
posterior draws. [`ThompsonAllocation`](@ref) is the same rule for rates of
cases over person-time.
"""
struct BinaryThompsonAllocation <: AbstractAllocationRule
    exponent::Float64
    bounds::Tuple{Float64, Float64}
    draws::Int
    function BinaryThompsonAllocation(exponent::Real, bounds::Tuple, draws::Integer)
        exponent >= 0 || throw(ArgumentError("exponent must not be negative"))
        draws >= 1 || throw(ArgumentError("draws must be at least 1"))
        return new(exponent, _check_bounds(bounds), draws)
    end
end

BinaryThompsonAllocation(; exponent::Real = 1.0, bounds = (0.1, 0.9), draws::Integer = 2000) =
    BinaryThompsonAllocation(exponent, bounds, draws)

"""
    TunedThompsonAllocation(; duration, bounds = (0.1, 0.9), draws = 2000)

Thompson sampling for a binary outcome, as [`BinaryThompsonAllocation`](@ref),
with an exponent that grows over the trial (Thall and Wathen 2007): `day /
duration` on the day of each update, and 1 from day `duration`, the expected
length of the trial. Allocation then stays near 0.5 early in the trial, when
the posterior rests on few cases.
"""
struct TunedThompsonAllocation <: AbstractAllocationRule
    duration::Float64
    bounds::Tuple{Float64, Float64}
    draws::Int
    function TunedThompsonAllocation(duration::Real, bounds::Tuple, draws::Integer)
        duration > 0 || throw(ArgumentError("duration must be positive"))
        draws >= 1 || throw(ArgumentError("draws must be at least 1"))
        return new(duration, _check_bounds(bounds), draws)
    end
end

TunedThompsonAllocation(; duration::Real, bounds = (0.1, 0.9), draws::Integer = 2000) =
    TunedThompsonAllocation(duration, bounds, draws)

"""
    probability_intervention_better(rng, summary; draws = 2000)

The posterior probability that a participant of the intervention arm is more
likely to have no case than one of the control arm, for the binary outcome and
uniform priors of [`BinaryThompsonAllocation`](@ref), estimated from `draws`
posterior draws. A trial can stop for efficacy once it passes a threshold.
`summary` is as for an [`AbstractAllocationRule`](@ref).
"""
function probability_intervention_better(rng::AbstractRNG, summary; draws::Integer = 2000)
    function posterior(arm)
        n, cases = summary.participants[arm], summary.cases[arm]
        0 <= cases <= n || throw(ArgumentError("cases must be between 0 and the participants"))
        return Beta(1 + n - cases, 1 + cases)
    end
    treated = rand(rng, posterior(:intervention), draws)
    control = rand(rng, posterior(:control), draws)
    return mean(treated .> control)
end

allocation_probability(rule::BinaryThompsonAllocation, rng, summary) = _tempered(
    probability_intervention_better(rng, summary; draws = rule.draws), rule.exponent, rule.bounds
)

allocation_probability(rule::TunedThompsonAllocation, rng, summary) = _tempered(
    probability_intervention_better(rng, summary; draws = rule.draws),
    min(summary.day / rule.duration, 1.0), rule.bounds
)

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
    simulate_trial(rng, model, design::AdaptiveTrial, intervention;
                   end_of_follow_up, kwargs...)

Simulate an [`AdaptiveTrial`](@ref) inside an outbreak of `model`, for a
simulator that defines this method, as the EpiBranch.jl extension does for a
`ModelSpec`.

The outbreak stops at each update of the allocation. The participants of the
days until the next update are enrolled from people not yet infected. Those
allocated to the intervention arm receive `intervention` on the day of their
enrolment. The trial can therefore change the outbreak it runs in.
`intervention` builds the intervention from a `(rng, individual)` callable that
gives the time at which each person receives it, as for
[`add_design`](@ref). The other keywords go to the simulator, such as
`n_initial`.

Returns a named tuple. Its `data` are the trial data on calendar time, one row
per participant, with the columns `arm`, `entry` (the day from which the
participant's cases count), `time` (the day of their case or the end of
follow-up), `event` and `enrolment`, for `CoxHazardRatio(entry = :entry)` or
[`arm_counts`](@ref) with `outcome = :event`. Its `allocation` holds the
probability of allocation to the intervention arm in force on each day from day
0, and its `state` the simulation.
"""
function simulate_trial end

_empty_summary() = (
    cases = (intervention = 0, control = 0), participants = (intervention = 0, control = 0),
    person_time = (intervention = 0.0, control = 0.0), day = 0,
)

function _summary(treated, enrolment, case_day, day, count_from)
    cases = Dict(true => 0, false => 0)
    people = Dict(true => 0, false => 0)
    time = Dict(true => 0.0, false => 0.0)
    for i in eachindex(treated)
        start = enrolment[i] + count_from
        stop = min(case_day[i], day)
        stop > start || continue
        people[treated[i]] += 1
        time[treated[i]] += stop - start
        cases[treated[i]] += case_day[i] <= day
    end
    return (
        cases = (intervention = cases[true], control = cases[false]),
        participants = (intervention = people[true], control = people[false]),
        person_time = (intervention = time[true], control = time[false]),
        day = day,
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

Returns a vector whose element `d + 1` is the hazard on day `d`, which can
serve as the daily rates of a `Steps` schedule for an external hazard.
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
