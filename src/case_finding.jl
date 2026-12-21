"""
    AbstractCaseFinding

Supertype of the ways a household study finds the secondary cases among the
contacts it follows, for [`find_cases`](@ref). A new way subtypes it and adds a
method of [`find_case`](@ref) and of [`scheduled_visits`](@ref).
"""
abstract type AbstractCaseFinding end

"""
    find_case(method, rng, onset) -> (; case, visits)

Draw whether `method` counts one contact as a case, and the number of home
visits made because of that contact. `onset` is the time of their illness
since the start of follow-up, or `NaN` for a contact who is not infected.
Every [`AbstractCaseFinding`](@ref) defines this method.
"""
function find_case end

"""
    scheduled_visits(method) -> Integer

The number of home visits `method` makes to every household, whatever its
contacts report; zero for a method that visits only because of a contact.
Every [`AbstractCaseFinding`](@ref) defines this method.
"""
function scheduled_visits end

# A probability given as a function of the time since onset, or as a number,
# which holds from onset and is zero before it.
_probability_at(p::Real) = (0 <= p <= 1) ? (t -> t >= 0 ? Float64(p) : 0.0) :
    throw(ArgumentError("a probability must be between 0 and 1"))
_probability_at(f) = f

"""
    SymptomReports(; sensitivity, specificity)

Contacts report their symptoms. A contact who meets a clinical case definition
is a case, with no laboratory confirmation. An infected contact meets the
definition with probability `sensitivity`. A contact who is not infected meets
it with probability `1 - specificity`.
"""
struct SymptomReports <: AbstractCaseFinding
    sensitivity::Float64
    specificity::Float64
    function SymptomReports(sensitivity::Real, specificity::Real)
        (0 <= sensitivity <= 1 && 0 <= specificity <= 1) ||
            throw(ArgumentError("sensitivity and specificity must be between 0 and 1"))
        return new(sensitivity, specificity)
    end
end

SymptomReports(; sensitivity::Real, specificity::Real) =
    SymptomReports(sensitivity, specificity)

_reports(m::SymptomReports, rng, onset) =
    rand(rng) < (isnan(onset) ? 1 - m.specificity : m.sensitivity)

find_case(m::SymptomReports, rng::AbstractRNG, onset::Real) =
    (case = _reports(m, rng, onset), visits = 0)

scheduled_visits(::SymptomReports) = 0

"""
    HomeVisits(days; detection, specificity = 1.0)

Every household is visited at each of the times `days` after the start of
follow-up. Every contact gives a specimen at each visit, and a contact with a
positive specimen is a case. `detection` is the probability that the specimen
of an infected contact is positive: a number, or a function of the time from
the onset of their illness to the specimen. A number holds for a specimen
taken at or after onset, and a specimen taken before onset is then negative.
A function is called with a negative time for a specimen taken before onset.
The specimen of a contact who is not infected is
positive with probability `1 - specificity`. Specimens are independent of each
other.
"""
struct HomeVisits{D} <: AbstractCaseFinding
    days::Vector{Float64}
    detection::D
    specificity::Float64
    function HomeVisits(days, detection, specificity::Real)
        isempty(days) && throw(ArgumentError("at least one visit is needed"))
        0 <= specificity <= 1 ||
            throw(ArgumentError("specificity must be between 0 and 1"))
        at = _probability_at(detection)
        return new{typeof(at)}(collect(Float64, days), at, specificity)
    end
end

HomeVisits(days; detection, specificity::Real = 1.0) =
    HomeVisits(days, detection, specificity)

scheduled_visits(m::HomeVisits) = length(m.days)

function find_case(m::HomeVisits, rng::AbstractRNG, onset::Real)
    case = false
    for day in m.days
        p = isnan(onset) ? 1 - m.specificity : m.detection(day - onset)
        # Every specimen is drawn, so that the random numbers a contact uses
        # do not depend on the results.
        case |= rand(rng) < p
    end
    return (case = case, visits = 0)
end

"""
    TriggeredVisits(reports::SymptomReports; detection = 1.0, delay = 0.0,
                    specificity = 1.0)

A contact who meets the case definition of `reports` is visited at home once,
`delay` after the onset of their illness, and gives a specimen. Only a contact
with a positive specimen is a case. `detection` and `specificity` are those of the specimen, as for
[`HomeVisits`](@ref). Each contact who reports costs one visit, infected or
not.
"""
struct TriggeredVisits{D} <: AbstractCaseFinding
    reports::SymptomReports
    detection::D
    delay::Float64
    specificity::Float64
    function TriggeredVisits(
            reports::SymptomReports, detection, delay::Real, specificity::Real
        )
        0 <= specificity <= 1 ||
            throw(ArgumentError("specificity must be between 0 and 1"))
        at = _probability_at(detection)
        return new{typeof(at)}(reports, at, delay, specificity)
    end
end

TriggeredVisits(
    reports::SymptomReports; detection = 1.0, delay::Real = 0.0, specificity::Real = 1.0
) = TriggeredVisits(reports, detection, delay, specificity)

function find_case(m::TriggeredVisits, rng::AbstractRNG, onset::Real)
    _reports(m.reports, rng, onset) || return (case = false, visits = 0)
    p = isnan(onset) ? 1 - m.specificity : m.detection(m.delay)
    return (case = rand(rng) < p, visits = 1)
end

scheduled_visits(::TriggeredVisits) = 0

"""
    find_cases(rng, data, method::AbstractCaseFinding; id = :id)

The secondary cases a household study finds with `method` among the contacts
in `data`, the result of [`case_ascertained_data`](@ref): one row per contact,
with `time` since the start of follow-up and `event` for those who fell ill.
The methods are [`SymptomReports`](@ref), [`HomeVisits`](@ref) and
[`TriggeredVisits`](@ref).

Each contact draws from a generator of their own, seeded from one number drawn
from `rng` and the value of the column `id`, or the row number when `data` has
no such column. That column must hold a different value for each contact, with
none missing. [`case_ascertained_data`](@ref) gives it. Two calls from copies
of the same `rng` then give a contact with the same `id` the same random
numbers, whatever rows are added to or dropped from `data` for other contacts,
such as a household brought in under one scenario only. Two methods compared
on the same `data` see the same random numbers for each contact. Keyed by
row, a contact keeps their draws only while every row before theirs stays.

Returns the data with `event` now `true` for the contacts counted as cases,
the infections of the input in a column `truly_infected`, and a column `visits` with
the home visits made because of each contact. The visits that
[`HomeVisits`](@ref) makes to every household are not in that column;
[`study_cost`](@ref) counts both. The result has no `time` column: a contact
wrongly counted as a case has no time of illness. It suits the estimators of a
risk, such as [`AttackRateRatio`](@ref) or [`ClusterRiskRatio`](@ref).
"""
function find_cases(
        rng::AbstractRNG, data, method::AbstractCaseFinding; id::Symbol = :id
    )
    columns = Tables.columntable(data)
    contacts = id in keys(columns) ? columns[id] : eachindex(columns.event)
    any(ismissing, contacts) &&
        throw(ArgumentError("the column named by `id` (`$id`) has missing values"))
    allunique(contacts) ||
        throw(ArgumentError("the column named by `id` (`$id`) has duplicate values"))
    found, visits = _find_cases(rng, method, contacts, columns.time, columns.event)
    kept = (; (k => columns[k] for k in keys(columns) if k ∉ (:time, :event))...)
    return DataFrame(
        (;
            kept..., event = found, truly_infected = collect(Bool, columns.event),
            visits = visits,
        )
    )
end

# A function barrier: the column types of a table are known only once it is
# read.
function _find_cases(rng, method, ids, times, events)
    found, visits = Vector{Bool}(undef, length(events)), Vector{Int}(undef, length(events))
    seed = _stream_seed(rng)
    for (i, (key, time, event)) in enumerate(zip(ids, times, events))
        contact = _stream(seed, key, :case_finding)
        result = find_case(method, contact, event ? Float64(time) : NaN)
        found[i], visits[i] = result.case, result.visits
    end
    return found, visits
end

"""
    affordable_households(budget; enrolment_cost, visit_cost = 0.0, visits = 0.0)

The number of households a case-ascertained study can enrol within `budget`,
when each household costs `enrolment_cost` to recruit and receives `visits`
home visits at `visit_cost` each: `budget / (enrolment_cost + visits *
visit_cost)`, rounded down (Klick, Leung and Cowling 2012). `visits` is the
number of scheduled visits, or the expected number for each household when
visits follow reports of illness.
"""
function affordable_households(
        budget::Real; enrolment_cost::Real, visit_cost::Real = 0.0, visits::Real = 0.0
    )
    budget >= 0 || throw(ArgumentError("budget must not be negative"))
    enrolment_cost > 0 || throw(ArgumentError("enrolment_cost must be positive"))
    (visit_cost >= 0 && visits >= 0) ||
        throw(ArgumentError("visit_cost and visits must not be negative"))
    return floor(Int, budget / (enrolment_cost + visits * visit_cost))
end

"""
    study_cost(data, method::AbstractCaseFinding; enrolment_cost, visit_cost,
        households = <those in data>)

The cost of the fieldwork of a case-ascertained household study: `enrolment_cost`
for each of the `households` recruited and `visit_cost` for each home visit.
The visits are those `method` makes to every household and those in the
`visits` column of `data`, the result of [`find_cases`](@ref) with `method`.

`households` defaults to the number of households in `data`.
[`case_ascertained_data`](@ref) leaves out a household with no contact to
follow, such as one whose other members are all co-primary cases. A study
that recruited such households gives their number, with the others, as
`households`.
"""
function study_cost(
        data, method::AbstractCaseFinding; enrolment_cost::Real, visit_cost::Real,
        households::Union{Nothing, Integer} = nothing
    )
    columns = Tables.columntable(data)
    followed = length(unique(columns.cluster))
    recruited = something(households, followed)
    recruited >= followed || throw(
        ArgumentError("households must be at least the $followed households in the data")
    )
    visits = recruited * scheduled_visits(method) + sum(columns.visits; init = 0)
    return recruited * enrolment_cost + visits * visit_cost
end
