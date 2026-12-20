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
    other_illness_spells(illness, rng, person, vaccinated, start, stop) -> Vector

The `(onset, end)` spells of one person that overlap `start` to `stop`, with
the arguments of [`other_illness_times`](@ref). The default gives each onset
a spell of no length.
"""
function other_illness_spells(illness::AbstractOtherIllness, rng, person, vaccinated, start, stop)
    return [(t, t) for t in other_illness_times(illness, rng, person, vaccinated, start, stop)]
end

_draw_duration(duration::Real, rng) = Float64(duration)
_draw_duration(duration, rng) = Float64(rand(rng, duration))

"""
    LastingIllness(hazard, duration)

Illness from other causes that recurs as [`RecurrentIllness`](@ref) does, at
`hazard` per unit time from time 0, and lasts for `duration`: a number, or a
distribution that `rand` draws from.
"""
struct LastingIllness{H, D} <: AbstractOtherIllness
    onsets::RecurrentIllness{H}
    duration::D
end

function LastingIllness(hazard::Union{Real, AbstractVector{<:Real}}, duration)
    duration isa Real && !(isfinite(duration) && duration >= 0) &&
        throw(ArgumentError("the duration of illness must be finite and not negative"))
    onsets = RecurrentIllness(hazard)
    return LastingIllness{typeof(onsets.hazard), typeof(duration)}(onsets, duration)
end

other_illness_times(illness::LastingIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real) =
    other_illness_times(illness.onsets, rng, person, vaccinated, start, stop)

function other_illness_spells(illness::LastingIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    onsets = other_illness_times(illness.onsets, rng, person, vaccinated, 0.0, stop)
    spells = [(t, t + _draw_duration(illness.duration, rng)) for t in onsets]
    return filter!(spell -> spell[2] >= start, spells)
end

"""
    AbstractTestingRule

Supertype of rules for when an ill person is tested; see [`testing_times`](@ref).
"""
abstract type AbstractTestingRule end

"""
    testing_times(rule, onset, finish, start, stop) -> Vector

The times at which `rule` tests a spell of illness from `onset` to `finish`,
within `start` to `stop`.
"""
function testing_times end

"""
    TestAtOnset()

Test an illness at its onset only.
"""
struct TestAtOnset <: AbstractTestingRule end

testing_times(::TestAtOnset, onset, finish, start, stop) =
    start <= onset <= stop ? [Float64(onset)] : Float64[]

# Whether a day with a test of illness from the infection is left out of the
# tests of other illness. A rule of one test per illness keeps both.
_shares_days(::AbstractTestingRule) = true
_shares_days(::TestAtOnset) = false

"""
    TestEachDay()

Test an illness at its onset and each day after it until it ends.
"""
struct TestEachDay <: AbstractTestingRule end

function testing_times(::TestEachDay, onset, finish, start, stop)
    # An illness with no end (`Inf`) runs to `stop`. An illness that ends
    # before its onset is still tested at its onset.
    last_day = isfinite(finish) ? finish - onset : stop - onset
    days = onset .+ (0:max(0, floor(Int, last_day)))
    return Float64[t for t in days if start <= t <= stop]
end

"""
    AbstractInfectionTest

Supertype of tests that give the result of each test; see [`test_positive`](@ref).
"""
abstract type AbstractInfectionTest end

"""
    test_positive(test, person, time, infection_illness) -> Bool

Whether `test` of the person (a row of the table) at `time` is positive.
`infection_illness` is `true` for illness from the infection under study.
"""
function test_positive end

"""
    CausalTest()

Positive exactly when the illness is from the infection under study.
"""
struct CausalTest <: AbstractInfectionTest end

test_positive(::CausalTest, person, time, infection_illness) = infection_illness

"""
    CurrentInfectionTest(; infected_from = :infection_time,
                         infected_until = :clearance_time)

Positive while the person is infected, from `infected_from` to
`infected_until` (columns of the table, both included), whatever the cause of
the illness. A missing or `NaN` start means never infected; a missing or `NaN`
end means still infected.
"""
struct CurrentInfectionTest <: AbstractInfectionTest
    infected_from::Symbol
    infected_until::Symbol
end

CurrentInfectionTest(; infected_from::Symbol = :infection_time, infected_until::Symbol = :clearance_time) =
    CurrentInfectionTest(infected_from, infected_until)

_missing_time(t) = ismissing(t) || isnan(t)

function test_positive(test::CurrentInfectionTest, person, time, infection_illness)
    from = Tables.getcolumn(person, test.infected_from)
    until = Tables.getcolumn(person, test.infected_until)
    _missing_time(from) && return false
    return from <= time && (_missing_time(until) || time <= until)
end

_other_illness(rate::Real) = RecurrentIllness(rate)
_other_illness(illness::AbstractOtherIllness) = illness

"""
    test_negative_data(rng, table; vaccinated = :vaccinated,
                       event_time = :event_time, event_end = nothing,
                       start = 0.0, stop, other_illness, care_seeking = 1.0,
                       testing = TestAtOnset(), test = CausalTest(),
                       exclude = nothing, columns = (), id = :id)

The data of a test-negative study: one row per illness tested between `start`
and `stop`, with the columns `person` (the row of the person in `table`),
`time` (the time of the test), `vaccinated` and `test_positive`. `columns`
names further columns of `table` to keep, such as the cluster of each person.

`table` has one row per person in the population, in any form Tables.jl reads.
`vaccinated` names the column that is `true` for vaccinated people. `event_time`
names the time of illness with the infection under study (`missing` or `NaN`
for none), which is the `time` of a test-positive row under the default `test`.
`event_end` names the time at which that illness ends, or is `nothing` for an
illness of no length. Illness from other causes is drawn for each person from
`other_illness`: an [`AbstractOtherIllness`](@ref), or a number for a
[`RecurrentIllness`](@ref) at that constant rate, as in Lewnard et al. (2018).

`testing` is an [`AbstractTestingRule`](@ref) that gives the times at which
each spell of illness is tested: [`TestAtOnset`](@ref) or [`TestEachDay`](@ref).
`test` is an [`AbstractInfectionTest`](@ref) that gives the result of each
test: with [`CausalTest`](@ref), illness from other causes tests negative; with
[`CurrentInfectionTest`](@ref), a person who is infected tests positive
whatever the cause of the illness.
Each test is made with probability `care_seeking`: a number, or a
function of vaccination status, of vaccination status and cause of illness
(`true` for the infection under study, `false` for another cause), or of
vaccination status, cause of illness and the row of the person.

Each person draws their illnesses and their care seeking from a generator of
their own, seeded from one number drawn from `rng` and the value of the column
`id`, or the row number when `table` has no such column. That column must
hold a different value for each person kept, with none missing. Two calls from copies
of the same `rng` then give a person the same illnesses and the same care
seeking, whatever changes for other people, such as an infection prevented in
one scenario. Scenarios that differ only in `care_seeking`,
`testing` or `test` share their illnesses.
"""
function test_negative_data(
        rng::AbstractRNG, table; vaccinated::Symbol = :vaccinated,
        event_time::Symbol = :event_time, event_end::Union{Nothing, Symbol} = nothing,
        start::Real = 0.0, stop::Real, testing = TestAtOnset(), test = CausalTest(),
        other_illness, care_seeking = 1.0,
        exclude::Union{Nothing, Symbol} = nothing, columns = (), id::Symbol = :id
    )
    stop > start || throw(ArgumentError("stop must be after start"))
    illness = _other_illness(other_illness)
    seeks_care = _care_seeking(care_seeking)
    testing isa AbstractTestingRule ||
        throw(ArgumentError("testing must be an AbstractTestingRule"))
    test isa AbstractInfectionTest ||
        throw(ArgumentError("test must be an AbstractInfectionTest"))
    event_end === nothing || event_end in Tables.columnnames(table) ||
        throw(ArgumentError("event_end names `$event_end`, which is not a column of table"))
    kept = Symbol.(collect(columns))
    for name in kept
        name in (:person, :time, :vaccinated, :test_positive) && throw(
            ArgumentError("columns cannot keep `$name`: it is a column of the result")
        )
        name in Tables.columnnames(table) ||
            throw(ArgumentError("columns names `$name`, which is not a column of table"))
    end
    person_out, time_out, vaccinated_out, positive = Int[], Float64[], Bool[], Bool[]
    rows = Any[]
    function add!(i, row, t, v, is_positive)
        push!(person_out, i)
        push!(time_out, t)
        push!(vaccinated_out, v)
        push!(positive, is_positive)
        return push!(rows, row)
    end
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
        tested_days = Set{Int}()
        if !_missing_time(t)
            e = event_end === nothing ? t : Tables.getcolumn(row, event_end)
            finish = _missing_time(e) ? t : e
            care = _stream(seed, key, :infection_care)
            for s in testing_times(testing, t, finish, start, stop)
                if rand(care) < seeks_care(v, true, row)
                    add!(i, row, s, v, test_positive(test, row, s, true))
                    push!(tested_days, floor(Int, s))
                end
            end
        end
        care = _stream(seed, key, :other_care)
        spells = other_illness_spells(illness, _stream(seed, key, :other_illness), row, v, start, stop)
        times = unique!(sort!(reduce(vcat, (testing_times(testing, a, b, start, stop) for (a, b) in spells); init = Float64[])))
        # A day on which the infection illness was tested is not tested again.
        for s in times
            u = rand(care)  # drawn on every day, so the stream does not depend on the infection
            _shares_days(testing) && floor(Int, s) in tested_days && continue
            u < seeks_care(v, false, row) &&
                add!(i, row, s, v, test_positive(test, row, s, false))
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
    one_test_per_person(rng, data; person = :person, time = :time,
                        test_positive = :test_positive)

Keep one test of each person in `data`: the earliest positive test, or else a
random negative test. The choice is seeded from one number drawn from `rng` and
the person's `person` value. Returns a `DataFrame` of the kept rows in their
original order.
"""
function one_test_per_person(
        rng::AbstractRNG, data; person::Symbol = :person, time::Symbol = :time,
        test_positive::Symbol = :test_positive
    )
    columns = Tables.columns(data)
    ids = Tables.getcolumn(columns, person)
    times = Tables.getcolumn(columns, time)
    positive = collect(Bool, Tables.getcolumn(columns, test_positive))
    seed = _stream_seed(rng)
    tests = Dict{Any, Vector{Int}}()
    for i in eachindex(ids)
        push!(get!(tests, ids[i], Int[]), i)
    end
    kept = Int[]
    for (id, rows) in tests
        cases = filter(i -> positive[i], rows)
        if isempty(cases)
            # Ordering by time makes the draw independent of the row order.
            negatives = sort(rows; by = i -> times[i])
            push!(kept, negatives[rand(_stream(seed, id, :one_test), 1:length(negatives))])
        else
            push!(kept, cases[argmin(times[cases])])
        end
    end
    return DataFrame(data)[sort!(kept), :]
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
