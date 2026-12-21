"""
    AbstractOtherIllness

Supertype of the illness from causes other than the infection under study. In
a test-negative study it tests negative. A new kind subtypes it and adds
a method of [`other_illness_times`](@ref).
"""
abstract type AbstractOtherIllness end

"""
    other_illness_times(illness, rng, person, vaccinated, start, stop) -> Vector

Draw the times of the illnesses of one person from the other causes of
`illness` between `start` and `stop`. `vaccinated` is `true` for a vaccinated
person and `person` is their row in the table given to `test_negative_data`.
Every [`AbstractOtherIllness`](@ref) defines this method.
"""
function other_illness_times end

"""
    other_illness_count(illness, rng, person, vaccinated, start, stop) -> Integer

Count the illnesses drawn by [`other_illness_times`](@ref).
"""
other_illness_count(illness, rng, person, vaccinated, start, stop) =
    length(other_illness_times(illness, rng, person, vaccinated, start, stop))

"""
    other_illness_episodes(illness, rng, person, vaccinated, start, stop) -> Vector

Draw the illnesses of one person from the other causes of `illness` as
`(onset, recovery)` pairs, each overlapping the time from `start` to `stop`.
The arguments are those of [`other_illness_times`](@ref). The default takes
each time that `other_illness_times` draws as an illness that ends at its
onset. An illness that lasts, such as [`EpisodicIllness`](@ref), defines this
method, which [`DailyTesting`](@ref) reads. A recovery must not be `NaN`:
[`DailyTesting`](@ref) stops with an error on one.
"""
other_illness_episodes(illness, rng, person, vaccinated, start, stop) =
    [(t, t) for t in other_illness_times(illness, rng, person, vaccinated, start, stop)]

# A hazard given for each day. A constant hazard is kept as a `Float64` rate.
struct _DailyHazard
    # Element `d + 1` is the cumulative hazard at time `d`.
    cumulative::Vector{Float64}
end

_other_hazard(rate::Real) = (isfinite(rate) && rate >= 0) ? Float64(rate) :
    throw(ArgumentError("the hazard of other illness must be finite and not negative"))
function _other_hazard(hazard::AbstractVector{<:Real})
    all(h -> isfinite(h) && h >= 0, hazard) ||
        throw(ArgumentError("the hazard of other illness must be finite and not negative"))
    return _DailyHazard(cumsum([0.0; hazard]))
end

_cumulative_hazard(rate::Float64, t) = rate * max(t, 0.0)
function _cumulative_hazard(h::_DailyHazard, t)
    cumulative = h.cumulative
    t <= 0 && return 0.0
    t >= length(cumulative) - 1 && return cumulative[end]
    day = floor(Int, t)
    return cumulative[day + 1] + (t - day) * (cumulative[day + 2] - cumulative[day + 1])
end

# The time at which the cumulative hazard reaches `target`, or `NaN` if it
# never does.
_time_at(rate::Float64, target) = rate > 0 ? target / rate : NaN
function _time_at(h::_DailyHazard, target)
    cumulative = h.cumulative
    target > cumulative[end] && return NaN
    # The first time the cumulative hazard reaches `target`, so that days of
    # zero hazard are skipped.
    k = searchsortedfirst(cumulative, target)
    k == 1 && return 0.0
    return k - 2 + (target - cumulative[k - 1]) / (cumulative[k] - cumulative[k - 1])
end

_first_illness(hazard, rng) = _time_at(hazard, randexp(rng))

"""
    RecurrentIllness(hazard)

Illness from other causes that can occur any number of times in the same
person, at `hazard` per unit time. `hazard` is a constant rate, or the hazard
of each day from day 0, element `d + 1` for the day from time `d` to `d + 1`,
with no illness after the last day. Lewnard et al. (2018) assume illness of
this kind at a constant rate.
"""
struct RecurrentIllness{H} <: AbstractOtherIllness
    hazard::H
end

function RecurrentIllness(hazard::Union{Real, AbstractVector{<:Real}})
    h = _other_hazard(hazard)
    return RecurrentIllness{typeof(h)}(h)
end

function other_illness_times(illness::RecurrentIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    low, high = _cumulative_hazard(illness.hazard, start), _cumulative_hazard(illness.hazard, stop)
    high == Inf && throw(ArgumentError("RecurrentIllness at a positive constant rate needs a finite `stop`: the number of its illnesses has no limit"))
    high > low || return Float64[]
    n = rand(rng, Poisson(high - low))
    return sort!([_time_at(illness.hazard, low + (high - low) * rand(rng)) for _ in 1:n])
end

"""
    ImmunisingIllness(hazard)

Illness from other causes that occurs at most once in each person, at
`hazard` per unit time from time 0 until the first illness. The person is then
immune. `hazard` is given as for [`RecurrentIllness`](@ref). Lewnard
et al. (2018, Web Appendix 1) show that the test-negative estimate is the same
as under recurrent illness.
"""
struct ImmunisingIllness{H} <: AbstractOtherIllness
    hazard::H
end

function ImmunisingIllness(hazard::Union{Real, AbstractVector{<:Real}})
    h = _other_hazard(hazard)
    return ImmunisingIllness{typeof(h)}(h)
end

function other_illness_times(illness::ImmunisingIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    t = _first_illness(illness.hazard, rng)
    return !isnan(t) && start <= t <= stop ? [t] : Float64[]
end

"""
    EpisodicIllness(rate, duration; ill_at_start = 0.0)

Illness from other causes that lasts and recurs. A person who is well falls
ill at `rate` per unit time and is well again `duration` later, a number or
a distribution drawn for each illness. Each person is ill at time 0 with
probability `ill_at_start`, for a new draw of `duration`. Over long follow-up
the share of people who are ill approaches `rate * d / (1 + rate * d)` for a
mean duration `d`. With a positive `rate`, [`test_negative_data`](@ref) needs
a finite `stop`.
"""
struct EpisodicIllness{D} <: AbstractOtherIllness
    rate::Float64
    duration::D
    ill_at_start::Float64
    function EpisodicIllness(rate::Real, duration; ill_at_start::Real = 0.0)
        (isfinite(rate) && rate >= 0) ||
            throw(ArgumentError("the rate of other illness must be finite and not negative"))
        0 <= ill_at_start <= 1 || throw(ArgumentError("ill_at_start must be between 0 and 1"))
        _check_duration(duration)
        return new{typeof(duration)}(Float64(rate), duration, Float64(ill_at_start))
    end
end

_check_duration(d::Real) = (isfinite(d) && d >= 0) ||
    throw(ArgumentError("the duration of other illness must be finite and not negative"))
_check_duration(d::UnivariateDistribution) = minimum(d) >= 0 ||
    throw(ArgumentError("the duration of other illness must not be negative"))
_check_duration(d) = throw(ArgumentError("the duration of other illness must be a number or a distribution"))

_draw_duration(d::Real, rng) = Float64(d)
_draw_duration(d::UnivariateDistribution, rng) = Float64(rand(rng, d))

function other_illness_episodes(illness::EpisodicIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    illness.rate > 0 && !isfinite(stop) && throw(
        ArgumentError("EpisodicIllness with a positive rate needs a finite `stop`: its illnesses recur without end")
    )
    episodes = Tuple{Float64, Float64}[]
    onset = rand(rng) < illness.ill_at_start ? 0.0 : _next_onset(illness, rng, 0.0)
    while isfinite(onset) && onset <= stop
        recovery = onset + _draw_duration(illness.duration, rng)
        recovery >= start && push!(episodes, (onset, recovery))
        onset = _next_onset(illness, rng, recovery)
    end
    return episodes
end

_next_onset(illness::EpisodicIllness, rng, well_from) =
    illness.rate > 0 ? well_from + randexp(rng) / illness.rate : Inf

other_illness_times(illness::EpisodicIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real) =
    [onset for (onset, _) in other_illness_episodes(illness, rng, person, vaccinated, start, stop) if onset >= start]

_other_illness(rate::Real) = RecurrentIllness(rate)
_other_illness(illness::AbstractOtherIllness) = illness

"""
    AbstractTestTiming

Supertype of the ways in which illness leads to tests in
[`test_negative_data`](@ref). A new way subtypes it and adds a method of
[`illness_tests`](@ref). A timing that wraps another one forwards
[`infection_start_column`](@ref) and [`infection_end_column`](@ref) to it.
Without them, the illness from the infection under study has no known end,
and [`DailyTesting`](@ref) stops with an error.
"""
abstract type AbstractTestTiming end

"""
    TestAtOnset()

Each illness leads to one test at its onset, with the probability that
`care_seeking` gives in [`test_negative_data`](@ref).
"""
struct TestAtOnset <: AbstractTestTiming end

"""
    DailyTesting(; until = :recovery_time)

A person is tested on each day of illness, with the probability that
`care_seeking` gives in [`test_negative_data`](@ref) for each chance of a
test. Illnesses that overlap, or that start when another ends, are one spell
of illness. The days of a spell are counted from its first onset, and the
spell has one chance of a test on each of these days that one of its
illnesses covers: an illness alone in its spell that lasts `d` days gives
`ceil(d)` chances, and one that ends at its onset gives one. An illness that
none of these days covers, such as one that ends at its onset between two of
them, also gets one chance of a test at its onset. The cause of a test is the
infection under study if illness with it covers the time of the test, and
another cause otherwise; an illness that ends at its onset covers its onset.
Illness with the infection under study lasts until the time in the column
`until` of the table, its [`infection_end_column`](@ref), which
[`person_table`](@ref) gives as `recovery_time`.
[`test_negative_data`](@ref) stops with an error when that column is absent
or is not finite for any person with an `event_time`, as for a model in
which some cases never recover. Illness from other causes lasts as
[`other_illness_episodes`](@ref) draws it.
"""
struct DailyTesting <: AbstractTestTiming
    until::Symbol
end

DailyTesting(; until::Symbol = :recovery_time) = DailyTesting(until)

"""
    infection_start_column(x) -> Union{Symbol, Nothing}

The column of the table that the timing or diagnostic test `x` reads as the
start of infection, or `nothing` if it reads none, which is the default.
[`test_negative_data`](@ref) stops with an error when the column is absent,
or when it is `missing` or `NaN` for any person with an `event_time`. A
timing or test written outside the package that reads the start of
infection defines this method, so that a person without one stops the study
with an error. [`InfectionAtTest`](@ref) defines it.
"""
infection_start_column(::Any) = nothing

"""
    infection_end_column(x) -> Union{Symbol, Nothing}

The column of the table that the timing or diagnostic test `x` reads as the
end of infection, or `nothing` if it reads none, which is the default.
[`test_negative_data`](@ref) stops with an error when the column is absent,
or when it is not finite for any person with an `event_time` or a finite
start of infection. For a timing, the illness from the infection under study
that [`illness_tests`](@ref) receives ends at the time in this column, or at
its onset if that time is earlier; without the column, its end is `NaN`.
A timing or test written outside the package that reads the end of
infection defines this method. [`DailyTesting`](@ref) and
[`InfectionAtTest`](@ref) define it.
"""
infection_end_column(::Any) = nothing
infection_end_column(timing::DailyTesting) = timing.until

"""
    illness_tests(timing, rng, person, illnesses, seeks_care, stop) -> Vector

Draw the tests of one person up to `stop` as `(time, cause)` pairs, `cause`
being `true` for a test of illness with the infection under study.
`illnesses` lists the illnesses of the person as `(onset, recovery, cause)`
triples. The illness from the infection under study ends at the time in the
column that [`infection_end_column`](@ref) of the timing names, and its end
is `NaN` for a timing that names none. A timing that needs the end of
illness stops with an error on `NaN`, as [`DailyTesting`](@ref) does. A
timing that wraps another one forwards `infection_start_column` and
`infection_end_column` to it.
`seeks_care(cause)` draws whether one chance of a test of illness of that
cause is taken, from a generator of the person kept for that cause. `rng` is
a generator of the person alone, for any other draw the timing makes, and
`person` is their row in the table. Every [`AbstractTestTiming`](@ref)
defines this method.
"""
function illness_tests end

function illness_tests(::TestAtOnset, rng::AbstractRNG, person, illnesses, seeks_care, stop::Real)
    tests = Tuple{Float64, Bool}[]
    for (onset, _, cause) in illnesses
        seeks_care(cause) && onset <= stop && push!(tests, (onset, cause))
    end
    return tests
end

function illness_tests(timing::DailyTesting, rng::AbstractRNG, person, illnesses, seeks_care, stop::Real)
    spells = sort!(
        [
            (onset, max(recovery, onset), cause)
                for (onset, recovery, cause) in illnesses
        ]; by = first
    )
    # Days are counted to `stop` while a spell lasts, which is for ever for
    # an illness that never ends, such as one from other causes written
    # outside the package.
    any(s -> !s[3] && isnan(s[2]), spells) && throw(
        ArgumentError(
            "DailyTesting needs the end of every illness, and `other_illness_episodes` gave an illness from another cause a `NaN` end"
        )
    )
    any(s -> s[3] && isnan(s[2]), spells) && throw(
        ArgumentError(
            "DailyTesting needs the end of every illness, and an illness from the infection has none: " *
                "a timing that wraps DailyTesting forwards `infection_end_column` to it"
        )
    )
    !isfinite(stop) && any(s -> s[2] == Inf, spells) && throw(
        ArgumentError("DailyTesting needs a finite `stop` when an illness never ends")
    )
    tests = Tuple{Float64, Bool}[]
    i = 1
    while i <= length(spells)
        # Illnesses that overlap or touch are one spell of illness, tested
        # once a day.
        recovery = spells[i][2]
        j = i
        while j < length(spells) && spells[j + 1][1] <= recovery
            j += 1
            recovery = max(recovery, spells[j][2])
        end
        spell = view(spells, i:j)
        # Days are counted past `stop` far enough to know which illnesses
        # starting by `stop` a day covers. Each day is the first onset plus a
        # whole number of days, the same sum as a recovery that many days
        # after that onset.
        days = Float64[]
        first_onset = spells[i][1]
        t = first_onset
        while t <= stop + 1 && any(s -> _ill_at(s, t), spell)
            push!(days, t)
            t = first_onset + length(days)
        end
        times = vcat(
            days,
            [s[1] for s in spell if s[1] <= stop && !any(d -> _ill_at(s, d), days)]
        )
        for t in sort!(unique!(times))
            t <= stop || break
            cause = any(s -> s[3] && _ill_at(s, t), spell)
            seeks_care(cause) && push!(tests, (t, cause))
        end
        i = j + 1
    end
    return tests
end

# An illness that ends at its onset covers its onset alone.
_ill_at((onset, recovery, _), t) = onset <= t && (t < recovery || t == onset)

_has_value(x) = !ismissing(x) && !isnan(x)
_is_finite(x) = !ismissing(x) && isfinite(x)

_recovery(person, column, onset) = max(Float64(Tables.getcolumn(person, column)), onset)

"""
    AbstractDiagnosticTest

Supertype of the tests in [`test_negative_data`](@ref), which decide whether
a test is positive. A new test subtypes it and adds a method of
[`tests_positive`](@ref).
"""
abstract type AbstractDiagnosticTest end

"""
    CauseOfIllness()

A test is positive when the illness tested is caused by the infection under
study, and negative when it has another cause.
"""
struct CauseOfIllness <: AbstractDiagnosticTest end

"""
    InfectionAtTest(; from = :infection_time, until = :recovery_time)

A test is positive when the person is infected at the time of the test, from
the time in the column `from` until the time in the column `until` of the
table. Illness from another cause is then positive in a person who is infected
at the same time, and illness with the infection under study is negative once
the person has recovered. An infection whose time in `until` is not after
its time in `from` is present at its time in `from` alone, as the illness it
causes covers its onset under [`DailyTesting`](@ref).
[`person_table`](@ref) gives the default columns, `infection_time` and
`recovery_time`, which are its [`infection_start_column`](@ref) and
[`infection_end_column`](@ref). [`test_negative_data`](@ref) stops with an
error when either column is absent, when `from` is `missing` or `NaN` for any
person with an `event_time`, and when `until` is not finite for any person
with an `event_time` or a finite time in `from`, as for a model in which some
cases never recover.
"""
struct InfectionAtTest <: AbstractDiagnosticTest
    from::Symbol
    until::Symbol
end

InfectionAtTest(; from::Symbol = :infection_time, until::Symbol = :recovery_time) =
    InfectionAtTest(from, until)

infection_start_column(test::InfectionAtTest) = test.from
infection_end_column(test::InfectionAtTest) = test.until

"""
    tests_positive(test, rng, person, cause, time) -> Bool

Whether `test` is positive for one test of the person whose row is `person`,
of illness from the infection under study if `cause` is `true` and from
another cause otherwise, at `time`. `rng` is a generator of the person alone,
for a test whose result is random, such as one that misses some infections.
Every [`AbstractDiagnosticTest`](@ref) defines this method. A test that reads
the start or end of infection from `person` also defines
[`infection_start_column`](@ref) or [`infection_end_column`](@ref).
"""
function tests_positive end

tests_positive(::CauseOfIllness, rng::AbstractRNG, person, cause::Bool, time::Real) = cause

function tests_positive(test::InfectionAtTest, rng::AbstractRNG, person, cause::Bool, time::Real)
    from, until = Tables.getcolumn(person, test.from), Tables.getcolumn(person, test.until)
    ismissing(from) && return false
    isfinite(from) && !_is_finite(until) && throw(
        ArgumentError(
            "InfectionAtTest needs a finite `$(test.until)` for every infected person, " *
                "and one infected at $from has `$until`"
        )
    )
    return _ill_at((from, until, nothing), time)
end

"""
    test_negative_data(rng, table; vaccinated = :vaccinated,
                       event_time = :event_time, start = 0.0, stop,
                       other_illness, care_seeking = 1.0,
                       testing = TestAtOnset(), test = CauseOfIllness(),
                       exclude = nothing, columns = (), id = :id)

The data of a test-negative study: one row per test between `start` and
`stop`, with the columns `person` (the row of the person in `table`), `time`
(the time of the test), `vaccinated` and `test_positive`. `columns` names
further columns of `table` to keep, such as the cluster of each person.

`table` has one row per person in the population, in any form Tables.jl reads.
`vaccinated` names the column that is `true` for vaccinated people. `event_time`
names the onset of illness with the infection under study (`missing` or `NaN`
for none). Illness from other causes is drawn for each person from
`other_illness`: an [`AbstractOtherIllness`](@ref), or a number for a
[`RecurrentIllness`](@ref) at that constant rate, as in Lewnard et al. (2018).

`testing`, an [`AbstractTestTiming`](@ref), says when illness leads to tests:
[`TestAtOnset`](@ref), one test at the onset of each illness, or
[`DailyTesting`](@ref), a test on each day of illness. Each chance of a test is
taken with probability `care_seeking`: a number, or a function of vaccination
status, of vaccination status and cause of illness (`true` for the infection
under study, `false` for another cause), or of vaccination status, cause of
illness and the row of the person. `test`, an [`AbstractDiagnosticTest`](@ref),
says which tests are positive: with [`CauseOfIllness`](@ref) those of illness
with the infection under study, with [`InfectionAtTest`](@ref) those of a
person infected at the time. `DailyTesting` reads the time of recovery from
`table`, and `InfectionAtTest` the times of infection and recovery, in columns
that [`person_table`](@ref) supplies. Each person with an `event_time` then
needs a time of infection that is not `missing` or `NaN`, and each person
with an `event_time` or a finite time of infection needs a finite time of
recovery. `stop` must be finite only for illness that would otherwise go on
without end: a [`RecurrentIllness`](@ref) or an [`EpisodicIllness`](@ref) at a
positive constant rate, and `DailyTesting` of an illness that never ends.

Each person draws their illnesses, their care seeking and their test results
from generators of their own, seeded from one number drawn from `rng`, the
value of the column `id`, or the row number when `table` has no such column,
and the purpose of the draw. That column must hold a different value for each
person kept, with none missing. Two calls from copies of the same `rng` then
give a person the same illnesses and the same care seeking, whatever changes
for other people, such as an infection prevented in one scenario. Scenarios
that differ only in `care_seeking`, `testing` or `test` share their
illnesses.
"""
function test_negative_data(
        rng::AbstractRNG, table; vaccinated::Symbol = :vaccinated,
        event_time::Symbol = :event_time, start::Real = 0.0, stop::Real,
        other_illness, care_seeking = 1.0,
        testing::AbstractTestTiming = TestAtOnset(),
        test::AbstractDiagnosticTest = CauseOfIllness(),
        exclude::Union{Nothing, Symbol} = nothing, columns = (), id::Symbol = :id
    )
    stop > start || throw(ArgumentError("stop must be after start"))
    illness = _other_illness(other_illness)
    seeks_care = _care_seeking(care_seeking)
    kept = Symbol.(collect(columns))
    for name in kept
        name in (:person, :time, :vaccinated, :test_positive) && throw(
            ArgumentError("columns cannot keep `$name`: it is a column of the result")
        )
        name in Tables.columnnames(table) ||
            throw(ArgumentError("columns names `$name`, which is not a column of table"))
    end
    starts = _columns(infection_start_column(testing), infection_start_column(test))
    ends = _columns(infection_end_column(testing), infection_end_column(test))
    illness_end = infection_end_column(testing)
    for name in union(starts, ends)
        name in Tables.columnnames(Tables.columns(table)) || throw(
            ArgumentError("the testing or the test reads `$name`, which is not a column of table")
        )
    end
    starts_lacking, ends_lacking = zeros(Int, length(starts)), zeros(Int, length(ends))
    person_out, time_out, vaccinated_out, positive = Int[], Float64[], Bool[], Bool[]
    rows = Any[]
    illnesses = Tuple{Float64, Float64, Bool}[]
    seed = _stream_seed(rng)
    has_id = id in Tables.columnnames(Tables.columns(table))
    seen = Set{Any}()
    for (i, row) in enumerate(Tables.rows(table))
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        key = has_id ? Tables.getcolumn(row, id) : i
        ismissing(key) &&
            throw(ArgumentError("the column named by `id` (`$id`) has missing values"))
        key in seen &&
            throw(ArgumentError("the column named by `id` (`$id`) has duplicate values"))
        push!(seen, key)
        v = Tables.getcolumn(row, vaccinated) === true
        t = Tables.getcolumn(row, event_time)
        empty!(illnesses)
        ill = !ismissing(t) && isfinite(t)
        lacking = false
        for (k, name) in enumerate(starts)
            (!ill || _has_value(Tables.getcolumn(row, name))) && continue
            starts_lacking[k] += 1
            lacking = true
        end
        # An infection without illness is read too, as by a test of illness
        # from another cause.
        if ill || any(name -> _is_finite(Tables.getcolumn(row, name)), starts)
            for (k, name) in enumerate(ends)
                _is_finite(Tables.getcolumn(row, name)) && continue
                ends_lacking[k] += 1
                lacking = true
            end
        end
        # Their tests are not drawn: the study is refused once every such
        # person is counted.
        lacking && continue
        if ill
            # With no end column named, the end is unknown: a timing that
            # needs it stops on the NaN.
            recovery = illness_end === nothing ? NaN : _recovery(row, illness_end, t)
            push!(illnesses, (t, recovery, true))
        end
        for (onset, recovery) in other_illness_episodes(illness, _stream(seed, key, :other_illness), row, v, start, stop)
            push!(illnesses, (onset, recovery, false))
        end
        # Care seeking for each cause, and test results, from streams of their
        # own: a change in one leaves the draws of the others as they were.
        infection_care, other_care = _stream(seed, key, :infection_care), _stream(seed, key, :other_care)
        seeks(cause) = rand(cause ? infection_care : other_care) < seeks_care(v, cause, row)
        results = _stream(seed, key, :test_result)
        for (s, cause) in illness_tests(testing, _stream(seed, key, :test_timing), row, illnesses, seeks, stop)
            start <= s <= stop || continue
            push!(person_out, i)
            push!(time_out, s)
            push!(vaccinated_out, v)
            push!(positive, tests_positive(test, results, row, cause, s))
            push!(rows, row)
        end
    end
    for (name, n) in zip(starts, starts_lacking)
        n == 0 || throw(
            ArgumentError(
                "the testing or the test reads `$name` as the start of infection, which is `missing` or `NaN` for $(_people(n)) with an event time"
            )
        )
    end
    for (name, n) in zip(ends, ends_lacking)
        n == 0 || throw(
            ArgumentError(
                "the testing or the test reads `$name` as the end of infection, which is not finite for $(_people(n)) with an event time or a start of infection. A simulated model ends an infection only with a terminal step, such as recovery, which every case must reach"
            )
        )
    end
    data = DataFrame(
        person = person_out, time = time_out, vaccinated = vaccinated_out,
        test_positive = positive
    )
    for name in kept
        data[!, name] = [Tables.getcolumn(row, name) for row in rows]
    end
    return data
end

_columns(names...) = unique!(Symbol[name for name in names if name !== nothing])

_people(n) = n == 1 ? "1 person" : "$n people"

_care_seeking(p::Real) = (0 <= p <= 1) ? ((_, _, _) -> p) :
    throw(ArgumentError("care_seeking must be between 0 and 1"))
function _care_seeking(f)
    hasmethod(f, Tuple{Bool, Bool, Any}) && return f
    hasmethod(f, Tuple{Bool, Bool}) && return (v, positive, _) -> f(v, positive)
    return (v, _, _) -> f(v)
end

"""
    TestNegativeOddsRatio()

Effectiveness as one minus the odds ratio of vaccination among test-positive
over test-negative people, with a Woolf interval on the log scale. It needs
the columns `vaccinated` and `test_positive`, as [`test_negative_data`](@ref)
returns them. When illness from other causes does not depend on vaccination,
the odds ratio estimates the ratio of the cumulative incidence of tested
illness, vaccinated over unvaccinated.
"""
struct TestNegativeOddsRatio <: AbstractEstimator end

estimate_effect(est::TestNegativeOddsRatio, data; level::Real = 0.95) =
    _effect_interval(log_ratio_se(est, data)..., level)

function log_ratio_se(::TestNegativeOddsRatio, data)
    columns = Tables.columntable(data)
    v, pos = collect(Bool, columns.vaccinated), collect(Bool, columns.test_positive)
    a, b = count(v .& pos), count(v .& .!pos)
    c, d = count(.!v .& pos), count(.!v .& .!pos)
    log_ratio = log(a) + log(d) - log(b) - log(c)
    se = sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return (log_ratio, se)
end

function _draw_rows(rng::AbstractRNG, rows::Vector{Int}, n::Integer)
    n >= 0 || throw(ArgumentError("the number of participants must not be negative"))
    return length(rows) <= n ? rows : rows[randperm(rng, length(rows))[1:n]]
end

"""
    sample_participants(rng, data; n_positive, n_negative,
                        test_positive = :test_positive)

Draw `n_positive` test-positive and `n_negative` test-negative rows of `data`
at random without replacement, or all of them where fewer exist. `data` is any
table Tables.jl reads, as [`test_negative_data`](@ref) returns it. The result
is a `DataFrame` of the drawn rows, in their original order.
"""
function sample_participants(
        rng::AbstractRNG, data; n_positive::Integer, n_negative::Integer,
        test_positive::Symbol = :test_positive
    )
    positive = collect(Bool, Tables.getcolumn(Tables.columns(data), test_positive))
    rows = sort!(
        vcat(
            _draw_rows(rng, findall(positive), n_positive),
            _draw_rows(rng, findall(.!positive), n_negative)
        )
    )
    return DataFrame(data)[rows, :]
end

# A total preorder on values of any type, for breaking ties between rows:
# values of a kind `isless` orders totally come first, kind by kind, and any
# other value is ordered by its `repr`. Comparing each kind apart keeps the
# order transitive in a column that mixes kinds.
function _tie_kind(value)
    value isa Union{Integer, AbstractFloat, Rational, AbstractIrrational} && return 1
    value isa AbstractChar && return 2
    value isa AbstractString && return 3
    value isa Symbol && return 4
    return 5
end

function _tie_cmp(a, b)
    kind_a, kind_b = _tie_kind(a), _tie_kind(b)
    kind_a == kind_b || return cmp(kind_a, kind_b)
    kind_a == 5 && return cmp(repr(a), repr(b))
    return isless(a, b) ? -1 : isless(b, a) ? 1 : 0
end

"""
    one_test_per_person(rng, data; person = :person, time = :time,
                        test_positive = :test_positive)

Keep one test of each person in `data`: their first positive test, or one of
their negative tests drawn at random if none is positive. A person who tests
negative and later positive is then a case. `data` is any table Tables.jl
reads, as [`test_negative_data`](@ref) returns it, and `person` names the
column that identifies each person, with none missing. The result is a
`DataFrame` of the kept rows, in their original order.

Each person draws the negative test they keep from a generator of their own,
seeded from one number drawn from `rng` and their value of `person`. Two calls
from copies of the same `rng` then keep the same test of a person, whatever
the order of the rows and whatever the tests of other people. Tests of one
person at the same time are ordered by the values of their columns, in the
order of the columns, so that which of them is kept depends only on the
contents of the rows. Numbers, characters, strings and symbols are ordered
with `isless`, each kind of value apart, and any other value by its `repr`.
"""
function one_test_per_person(
        rng::AbstractRNG, data; person::Symbol = :person, time::Symbol = :time,
        test_positive::Symbol = :test_positive
    )
    columns = Tables.columns(data)
    ids = Tables.getcolumn(columns, person)
    any(ismissing, ids) &&
        throw(ArgumentError("the column named by `person` (`$person`) has missing values"))
    times = Tables.getcolumn(columns, time)
    positive = collect(Bool, Tables.getcolumn(columns, test_positive))
    values_of = [Tables.getcolumn(columns, name) for name in Tables.columnnames(columns)]
    function earlier(i, j)
        isless(times[i], times[j]) && return true
        isless(times[j], times[i]) && return false
        for column in values_of
            order = _tie_cmp(column[i], column[j])
            order == 0 || return order < 0
        end
        return false
    end
    first_positive = Dict{eltype(ids), Int}()
    negatives = Dict{eltype(ids), Vector{Int}}()
    for i in eachindex(positive)
        if positive[i]
            j = get(first_positive, ids[i], 0)
            (j == 0 || earlier(i, j)) && (first_positive[ids[i]] = i)
        else
            push!(get!(negatives, ids[i], Int[]), i)
        end
    end
    seed = _stream_seed(rng)
    rows = collect(values(first_positive))
    for (id, own) in negatives
        haskey(first_positive, id) && continue
        # In a total order of the rows, so that the test drawn does not depend
        # on the order of the rows.
        sort!(own; lt = earlier)
        push!(rows, own[rand(_stream(seed, id, :one_test), eachindex(own))])
    end
    return DataFrame(data)[sort!(rows), :]
end

"""
    match_test_negatives(rng, data; stratum, ratio = 1, person = nothing,
                         time = nothing, test_positive = :test_positive)

Pair each test-positive row of `data` with up to `ratio` test-negative rows of
the same value of the column `stratum`, each test-negative used at most once.
Cases and test-negatives are taken in random order. A case without a
test-negative is dropped, as are unused test-negatives. A case with fewer than
`ratio` available keeps those it has.

When the columns `person` and `time` are given, the test-negative of a person
is never paired with a later positive test of the same person.

Returns a `DataFrame` of the paired rows. Its column `matched_set` numbers the
matched sets, each listing its case first, and can serve as the strata of an
estimator.
"""
function match_test_negatives(
        rng::AbstractRNG, data; stratum::Symbol, ratio::Integer = 1,
        person::Union{Nothing, Symbol} = nothing,
        time::Union{Nothing, Symbol} = nothing,
        test_positive::Symbol = :test_positive
    )
    ratio >= 1 || throw(ArgumentError("ratio must be at least 1"))
    (person === nothing) == (time === nothing) ||
        throw(ArgumentError("person and time are given together or not at all"))
    columns = Tables.columns(data)
    positive = collect(Bool, Tables.getcolumn(columns, test_positive))
    strata = Tables.getcolumn(columns, stratum)
    ids = person === nothing ? nothing : Tables.getcolumn(columns, person)
    times = time === nothing ? nothing : Tables.getcolumn(columns, time)

    negatives = Dict{Any, Vector{Int}}()
    for i in findall(.!positive)
        push!(get!(negatives, strata[i], Int[]), i)
    end
    rows, sets = Int[], Int[]
    set = 0
    for case in findall(positive)[randperm(rng, count(positive))]
        pool = get(negatives, strata[case], Int[])
        eligible = findall(pool) do j
            ids === nothing || !isequal(ids[j], ids[case]) || !(times[case] > times[j])
        end
        isempty(eligible) && continue
        chosen = eligible[randperm(rng, length(eligible))[1:min(ratio, length(eligible))]]
        set += 1
        append!(rows, case, pool[chosen])
        append!(sets, fill(set, 1 + length(chosen)))
        deleteat!(pool, sort!(chosen))
    end
    result = DataFrame(data)[rows, :]
    result.matched_set = sets
    return result
end

"""
    MantelHaenszelOddsRatio(; strata)

Effectiveness as one minus the Mantel-Haenszel odds ratio pooled over the
strata named by the `strata` column (one stratum if `nothing`), with a Wald
interval on the log scale. If the pooled numerator is zero but the
denominator is not, the effect is 1 with a `NaN` interval. If the
denominator is zero but the numerator is not, the effect is `-Inf`. If both
are zero, everything is `NaN`.
"""
struct MantelHaenszelOddsRatio <: AbstractEstimator
    strata::Union{Nothing, Symbol}
end

MantelHaenszelOddsRatio(; strata::Union{Nothing, Symbol} = nothing) =
    MantelHaenszelOddsRatio(strata)

estimate_effect(est::MantelHaenszelOddsRatio, data; level::Real = 0.95) =
    _effect_interval(log_ratio_se(est, data)..., level)

function log_ratio_se(est::MantelHaenszelOddsRatio, data)
    columns = Tables.columntable(data)
    v, pos = collect(Bool, columns.vaccinated), collect(Bool, columns.test_positive)
    strata = _strata_rows(_groups(columns, est.strata, length(v)))
    R = S = PR = PS_QR = QS = 0.0
    for rows in strata
        a = count(i -> v[i] && pos[i], rows)
        b = count(i -> v[i] && !pos[i], rows)
        c = count(i -> !v[i] && pos[i], rows)
        d = count(i -> !v[i] && !pos[i], rows)
        n = a + b + c + d
        r, s = a * d / n, b * c / n
        p, q = (a + d) / n, (b + c) / n
        R += r
        S += s
        PR += p * r
        PS_QR += p * s + q * r
        QS += q * s
    end
    (R > 0 && S > 0) || return (log(R) - log(S), NaN)
    variance = PR / (2 * R^2) + PS_QR / (2 * R * S) + QS / (2 * S^2)
    return (log(R) - log(S), sqrt(variance))
end
