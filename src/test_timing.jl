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

A person is tested on each day of illness, each test taken with the probability given by `care_seeking`. Illnesses that overlap form one spell, with one chance of a test on each day from its first onset while one of them lasts. An illness shorter than a day gives one chance at its onset. A test is of the infection under study when that illness covers its time. Illness with the infection under study lasts until the time in the column `until`, which [`person_table`](@ref) reports as `recovery_time`. It must be finite for each person with an `event_time`; otherwise `test_negative_data` raises an error.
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
`illnesses` lists the illnesses of the person as named tuples
`(onset, recovery, cause)`, which also destructure by position. The illness from the infection under study ends at the time in the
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
            (onset = onset, recovery = max(recovery, onset), cause = cause)
                for (onset, recovery, cause) in illnesses
        ]; by = first
    )
    # Days are counted to `stop` while a spell lasts. A spell with an illness
    # that never ends, such as one from other causes written outside the
    # package, lasts for ever.
    any(s -> !s.cause && isnan(s.recovery), spells) && throw(
        ArgumentError(
            "DailyTesting needs the end of every illness, and `other_illness_episodes` gave an illness from another cause a `NaN` end"
        )
    )
    any(s -> s.cause && isnan(s.recovery), spells) && throw(
        ArgumentError(
            "DailyTesting needs the end of every illness, and an illness from the infection has none: " *
                "a timing that wraps DailyTesting forwards `infection_end_column` to it"
        )
    )
    !isfinite(stop) && any(s -> s.recovery == Inf, spells) && throw(
        ArgumentError("DailyTesting needs a finite `stop` when an illness never ends")
    )
    tests = Tuple{Float64, Bool}[]
    i = 1
    while i <= length(spells)
        # Illnesses that overlap or touch are one spell of illness, tested
        # once a day.
        recovery = spells[i].recovery
        j = i
        while j < length(spells) && spells[j + 1].onset <= recovery
            j += 1
            recovery = max(recovery, spells[j].recovery)
        end
        spell = view(spells, i:j)
        # Days are counted past `stop` far enough to know which illnesses
        # starting by `stop` a day covers. Each day is the first onset plus a
        # whole number of days, the same sum as a recovery that many days
        # after that onset.
        days = Float64[]
        first_onset = spells[i].onset
        t = first_onset
        while t <= stop + 1 && any(s -> _ill_at(s, t), spell)
            push!(days, t)
            t = first_onset + length(days)
        end
        times = vcat(
            days,
            [s.onset for s in spell if s.onset <= stop && !any(d -> _ill_at(s, d), days)]
        )
        for t in sort!(unique!(times))
            t <= stop || break
            cause = any(s -> s.cause && _ill_at(s, t), spell)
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
