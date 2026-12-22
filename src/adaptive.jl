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
calls it at each update of the allocation. The value must lie between 0 and 1;
`simulate_trial` throws an `ArgumentError` for any other value, including `NaN`.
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
    RSIHRAllocation(; bounds = (0.1, 0.9))

Response-adaptive allocation by the rule of [Rosenberger2001](@citet)
for a binary outcome, as [Johnson2022](@citet) apply it to a vaccine trial.
With `p` the share of participants of an arm without a case
so far, the probability of allocating to the intervention arm is
`sqrt(p_intervention) / (sqrt(p_intervention) + sqrt(p_control))`, kept within
`bounds`. For a given variance of the estimated difference in `p` between the
arms, this allocation gives the fewest expected cases. The probability is 0.5
while an arm has no participants or no participant of either arm is without a
case.

Bounds of 0 and 1 let the rule close an arm for good: an arm in which every
participant so far is a case gets no further participants, and its share can
then never change.
"""
struct RSIHRAllocation <: AbstractAllocationRule
    bounds::Tuple{Float64, Float64}
    RSIHRAllocation(; bounds = (0.1, 0.9)) = new(_check_bounds(bounds))
end

function allocation_probability(rule::RSIHRAllocation, rng, summary)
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
    NeymanAllocation(; bounds = (0.1, 0.9)) = new(_check_bounds(bounds))
end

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
    AbstractOutcomeModel

Supertype of the models of the cases in each arm from which
[`probability_of_superiority`](@ref) and [`ThompsonAllocation`](@ref) take a
posterior. A new model subtypes it and adds a method of
`InterventionStudies.arm_posterior(outcome, summary, arm)`.
"""
abstract type AbstractOutcomeModel end

"""
    arm_posterior(outcome, summary, arm)

The posterior distribution of the risk of a case in `arm` (`:intervention` or
`:control`) under the `outcome` model, given the `summary` of the trial so far
that [`AbstractAllocationRule`](@ref) describes. The measure of risk is for the
model to choose, as long as a lower value is better.
"""
function arm_posterior end

"""
    RateOutcome()

Cases as events over person-time. The rate of cases in an arm has a gamma
posterior, with shape one plus the cases and rate one plus the person-time.
"""
struct RateOutcome <: AbstractOutcomeModel end

arm_posterior(::RateOutcome, summary, arm) =
    Gamma(1 + summary.cases[arm], 1 / (1 + summary.person_time[arm]))

"""
    BinaryOutcome()

Each participant either becomes a case or does not. The probability of a case
in an arm has a beta posterior from a uniform prior: `Beta(1 + cases, 1 + n -
cases)`, with `n` the participants of the arm.
"""
struct BinaryOutcome <: AbstractOutcomeModel end

function arm_posterior(::BinaryOutcome, summary, arm)
    n, cases = summary.participants[arm], summary.cases[arm]
    0 <= cases <= n || throw(ArgumentError("cases must be between 0 and the participants"))
    return Beta(1 + cases, 1 + n - cases)
end

"""
    probability_of_superiority(rng, summary; outcome = RateOutcome(), draws = 2000)

The posterior probability that the risk of a case is lower in the intervention
arm than in the control arm, under the `outcome` model
([`RateOutcome`](@ref) or [`BinaryOutcome`](@ref)) and estimated from `draws`
posterior draws. A trial can stop for efficacy once it passes a threshold.
`summary` is as for an [`AbstractAllocationRule`](@ref). For whole numbers of
cases and participants, `probability_of_superiority(counts::ArmCounts)` gives
the binary probability exactly.
"""
function probability_of_superiority(
        rng::AbstractRNG, summary;
        outcome::AbstractOutcomeModel = RateOutcome(), draws::Integer = 2000
    )
    draws >= 1 || throw(ArgumentError("draws must be at least 1"))
    treated = rand(rng, arm_posterior(outcome, summary, :intervention), draws)
    control = rand(rng, arm_posterior(outcome, summary, :control), draws)
    return mean(treated .< control)
end

"""
    ThompsonAllocation(; outcome = RateOutcome(), exponent = 0.5,
                       bounds = (0.1, 0.9), draws = 2000)

Response-adaptive allocation by Thompson sampling, in the form of
[ThallWathen2007](@citet). The probability of allocating to the intervention arm is
`q^c / (q^c + (1 - q)^c)`, kept within `bounds`. `q` is the
[`probability_of_superiority`](@ref) of the intervention under the `outcome`
model, estimated from `draws` posterior draws, and `c` is the `exponent`. An
exponent of 0 gives equal allocation, and an exponent of 1 allocates with
probability `q`.

The exponent can also be a function of the `summary` that
[`AbstractAllocationRule`](@ref) describes, for an exponent that grows over the
trial. Allocation then stays near 0.5 early on, when the posterior rests on few
cases. Thall and Wathen use the participants so far over twice the planned
number, `s -> sum(s.participants) / (2 * 500)` for a trial of 500 participants.
[Johnson2022](@citet) use the day of the update over the expected length of the
trial, `s -> min(s.day / 100, 1)` for a trial of 100 days.
"""
struct ThompsonAllocation{O <: AbstractOutcomeModel, E} <: AbstractAllocationRule
    outcome::O
    exponent::E
    bounds::Tuple{Float64, Float64}
    draws::Int
    function ThompsonAllocation(;
            outcome::AbstractOutcomeModel = RateOutcome(), exponent = 0.5,
            bounds::Tuple = (0.1, 0.9), draws::Integer = 2000
        )
        exponent isa Real && _check_exponent(exponent)
        draws >= 1 || throw(ArgumentError("draws must be at least 1"))
        return new{typeof(outcome), typeof(exponent)}(
            outcome, exponent, _check_bounds(bounds), draws
        )
    end
end

function _check_exponent(exponent)
    exponent >= 0 || throw(ArgumentError("exponent must not be negative"))
    return exponent
end

_exponent(exponent::Real, summary) = exponent
_exponent(exponent, summary) = _check_exponent(exponent(summary))

function allocation_probability(rule::ThompsonAllocation, rng, summary)
    q = probability_of_superiority(rng, summary; outcome = rule.outcome, draws = rule.draws)
    c = _exponent(rule.exponent, summary)
    return clamp(q^c / (q^c + (1 - q)^c), rule.bounds...)
end

"""
    AdaptiveTrial(; rule = FixedAllocation(), interval = 7, enrolment_rate,
                  enrolment_end, count_from = 0, follow_up = Inf)

An individually randomised trial with continuous enrolment, `enrolment_rate`
participants a day (Poisson) until day `enrolment_end`, each receiving the
intervention on enrolment. The probability of allocation to the intervention arm is set by `rule`
and updated every `interval` days from the cases and person-time so far.
Cases in the first `count_from` days after enrolment, while the intervention takes
effect, are not counted, and those people are not followed further. Each
participant is followed for `follow_up` days after enrolment. Later cases are
left out of the data and of the summaries the rule reads.
Simulate with [`simulate_trial`](@ref).
"""
struct AdaptiveTrial{R <: AbstractAllocationRule}
    rule::R
    interval::Int
    enrolment_rate::Float64
    enrolment_end::Int
    count_from::Int
    follow_up::Float64
    function AdaptiveTrial(;
            rule::AbstractAllocationRule = FixedAllocation(), interval::Integer = 7,
            enrolment_rate::Real, enrolment_end::Integer, count_from::Integer = 0,
            follow_up::Real = Inf
        )
        interval >= 1 || throw(ArgumentError("interval must be at least 1"))
        enrolment_rate > 0 || throw(ArgumentError("enrolment_rate must be positive"))
        count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
        follow_up > count_from || throw(ArgumentError("follow_up must be longer than count_from"))
        return new{typeof(rule)}(
            rule, interval, float(enrolment_rate), enrolment_end, count_from, float(follow_up)
        )
    end
end

# An AdaptiveTrial is not an AbstractDesign: it has no allocation unit or
# analysis data of its own. The functions for designs say so instead of
# raising a MethodError.
_not_a_design(f) = throw(
    ArgumentError(
        "AdaptiveTrial is not an AbstractDesign, so `$f` does not accept it: " *
            "simulate it with `simulate_trial` and analyse the `data` it returns"
    )
)
trial_data(source, ::AdaptiveTrial; kwargs...) = _not_a_design(:trial_data)
arm_counts(source, ::AdaptiveTrial, analysis_times; kwargs...) = _not_a_design(:arm_counts)
group_sequential(source, ::AdaptiveTrial, estimator; kwargs...) = _not_a_design(:group_sequential)
permutation_test(rng::AbstractRNG, table, ::AdaptiveTrial, estimator; kwargs...) =
    _not_a_design(:permutation_test)
analysis_data(table, ::AdaptiveTrial; kwargs...) = _not_a_design(:analysis_data)
allocation_unit(::AdaptiveTrial) = _not_a_design(:allocation_unit)
assign(::AdaptiveTrial, rng::AbstractRNG, unit...) = _not_a_design(:assign)
add_design(model, ::AdaptiveTrial, intervention) = _not_a_design(:add_design)

"""
    simulate_trial(rng, model, design::AdaptiveTrial, intervention;
                   end_of_follow_up, event = :infection, kwargs...)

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
`n_initial`. `event` names the endpoint, as in [`trial_data`](@ref). A case is
the time of that event, in the data and in the summaries the rule reads.

Returns a named tuple. Its `data` are the trial data on calendar time, one row
per participant, with the columns `arm`, `entry` (the day from which the
participant's cases count), `time` (the day of their case or the end of
their follow-up), `event` and `enrolment`, for `CoxHazardRatio(entry = :entry)` or
[`arm_counts`](@ref). Its `allocation` holds the
probability of allocation to the intervention arm in force on each day from day
0, and its `state` the simulation.
"""
function simulate_trial end

"""
    adaptive_summary(treated, enrolment, case_time, day, design::AdaptiveTrial)

The summary of an [`AdaptiveTrial`](@ref) on `day` that an allocation rule
reads. Each participant has an entry in `treated` (`true` for the intervention
arm), `enrolment` (day of enrolment) and `case_time` (day of the case, `Inf` for
none).

A participant counts from `enrolment + design.count_from` and stops counting at
the earliest of `day`, their case and `enrolment + design.follow_up`. A
participant whose case is not after the day counting starts, or whose counting
would not start before `day`, is left out.

Returns a named tuple with `cases`, `participants` and `person_time`, each a
named tuple `(intervention, control)`, and `day`.
"""
function adaptive_summary(treated, enrolment, case_time, day, design::AdaptiveTrial)
    cases = Dict(true => 0, false => 0)
    people = Dict(true => 0, false => 0)
    time = Dict(true => 0.0, false => 0.0)
    for i in eachindex(treated)
        start = enrolment[i] + design.count_from
        stop = min(case_time[i], day, enrolment[i] + design.follow_up)
        stop > start || continue
        people[treated[i]] += 1
        time[treated[i]] += stop - start
        cases[treated[i]] += case_time[i] <= stop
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
