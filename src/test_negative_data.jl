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

`table` has one row per person, such as [`person_table`](@ref) gives. Illness with the infection under study starts at `event_time`, and illness from other causes is drawn from `other_illness`, an [`AbstractOtherIllness`](@ref) or a constant rate. `testing` says when illness leads to a test ([`TestAtOnset`](@ref), [`DailyTesting`](@ref)), `care_seeking` the probability that each chance of a test is taken (a number, or a function of vaccination status, cause of illness and the row of the person), and `test` the tests that are positive ([`CauseOfIllness`](@ref), [`InfectionAtTest`](@ref)).

`id` must hold a different, non-missing value for each person kept; without an `id` column the row number is used. `stop` must be finite unless illness always ends. A `RecurrentIllness` or `EpisodicIllness` at a positive rate, or a `DailyTesting` illness that never ends, needs a finite `stop`. `InfectionAtTest` needs infection and recovery times in `table`, finite for each person with an `event_time`.

Each person draws from generators of their own, keyed by `id`. Runs from copies of `rng` then give everyone the same illnesses, whatever changes for other people.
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
    kept = _kept_columns(table, columns)
    starts = _columns(infection_start_column(testing), infection_start_column(test))
    ends = _columns(infection_end_column(testing), infection_end_column(test))
    for name in union(starts, ends)
        name in Tables.columnnames(Tables.columns(table)) || throw(
            ArgumentError("the testing or the test reads `$name`, which is not a column of table")
        )
    end
    people = _participants(table, vaccinated, event_time, exclude, id, starts, ends)
    seed = _stream_seed(rng)
    person_out, time_out, vaccinated_out, positive = Int[], Float64[], Bool[], Bool[]
    rows = Any[]
    for person in people
        for (s, result) in _person_tests(
                seed, person, illness, seeks_care, testing, test,
                infection_end_column(testing), start, stop
            )
            push!(person_out, person.index)
            push!(time_out, s)
            push!(vaccinated_out, person.vaccinated)
            push!(positive, result)
            push!(rows, person.row)
        end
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

function _kept_columns(table, columns)
    kept = Symbol.(collect(columns))
    for name in kept
        name in (:person, :time, :vaccinated, :test_positive) && throw(
            ArgumentError("columns cannot keep `$name`: it is a column of the result")
        )
        name in Tables.columnnames(table) ||
            throw(ArgumentError("columns names `$name`, which is not a column of table"))
    end
    return kept
end

# The people who are kept, after the checks of their `id` and of the columns
# of the start and end of infection that the timing and the test read.
function _participants(table, vaccinated, event_time, exclude, id, starts, ends)
    starts_lacking, ends_lacking = zeros(Int, length(starts)), zeros(Int, length(ends))
    people = NamedTuple[]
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
        t = Tables.getcolumn(row, event_time)
        ill = !ismissing(t) && isfinite(t)
        for (k, name) in enumerate(starts)
            (!ill || _has_value(Tables.getcolumn(row, name))) && continue
            starts_lacking[k] += 1
        end
        # An infection without illness is read too, as by a test of illness
        # from another cause.
        if ill || any(name -> _is_finite(Tables.getcolumn(row, name)), starts)
            for (k, name) in enumerate(ends)
                _is_finite(Tables.getcolumn(row, name)) && continue
                ends_lacking[k] += 1
            end
        end
        push!(
            people, (
                index = i, row = row, key = key,
                vaccinated = Tables.getcolumn(row, vaccinated) === true,
                event_time = ill ? Float64(t) : nothing,
            )
        )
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
    return people
end

# The times and results of the tests of one person, drawn from generators of
# their own, keyed by `key`.
function _person_tests(seed, person, illness, seeks_care, testing, test, illness_end, start, stop)
    (; row, key, vaccinated) = person
    illnesses = NamedTuple{(:onset, :recovery, :cause), Tuple{Float64, Float64, Bool}}[]
    if person.event_time !== nothing
        # With no end column named, the end is unknown: a timing that
        # needs it stops on the NaN.
        recovery = illness_end === nothing ? NaN : _recovery(row, illness_end, person.event_time)
        push!(illnesses, (onset = person.event_time, recovery = recovery, cause = true))
    end
    for (onset, recovery) in other_illness_episodes(illness, _stream(seed, key, :other_illness), row, vaccinated, start, stop)
        push!(illnesses, (onset = onset, recovery = recovery, cause = false))
    end
    # Care seeking for each cause, and test results, from streams of their
    # own: a change in one leaves the draws of the others as they were.
    infection_care, other_care = _stream(seed, key, :infection_care), _stream(seed, key, :other_care)
    seeks(cause) = rand(cause ? infection_care : other_care) < seeks_care(vaccinated, cause, row)
    tests = illness_tests(testing, _stream(seed, key, :test_timing), row, illnesses, seeks, stop)
    results = _stream(seed, key, :test_result)
    return [
        (s, tests_positive(test, results, row, cause, s))
            for (s, cause) in tests if start <= s <= stop
    ]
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
