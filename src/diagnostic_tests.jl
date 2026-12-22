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

