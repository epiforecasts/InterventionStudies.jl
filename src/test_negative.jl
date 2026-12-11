"""
    AbstractOtherIllness

Supertype of the illness from causes other than the infection under study. In
a test-negative study it tests negative. A new kind subtypes it and adds
a method of [`other_illness_count`](@ref).
"""
abstract type AbstractOtherIllness end

"""
    other_illness_count(illness, rng, person, vaccinated, start, stop) -> Integer

Draw the number of illnesses of one person from the other causes of `illness`
between `start` and `stop`. `vaccinated` is `true` for a vaccinated person, as
[`test_negative_data`](@ref) reads it, for illness that depends on
vaccination. `person` is the row of the person in the table given to
`test_negative_data`, with all its columns, for illness that depends on
anything else about them. Every [`AbstractOtherIllness`](@ref) defines this
method.
"""
function other_illness_count end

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

function other_illness_count(illness::RecurrentIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    expected = _cumulative_hazard(illness.hazard, stop) - _cumulative_hazard(illness.hazard, start)
    return expected > 0 ? rand(rng, Poisson(expected)) : 0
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

function other_illness_count(illness::ImmunisingIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    t = _first_illness(illness.hazard, rng)
    return !isnan(t) && start <= t <= stop ? 1 : 0
end

_other_illness(rate::Real) = RecurrentIllness(rate)
_other_illness(illness::AbstractOtherIllness) = illness

"""
    test_negative_data(rng, table; vaccinated = :vaccinated,
                       event_time = :event_time, start = 0.0, stop,
                       other_illness, care_seeking = 1.0,
                       exclude = nothing)

The data of a test-negative study: one row per illness tested between `start`
and `stop`, with the columns `vaccinated` and `test_positive`.

`table` has one row per person in the population, in any form Tables.jl reads.
`vaccinated` names the column that is `true` for vaccinated people. `event_time`
names the time of illness with the infection under study (`missing` or `NaN`
for none). Illness from other causes tests negative. It is drawn for each
person from `other_illness`: an [`AbstractOtherIllness`](@ref), or a number
for a [`RecurrentIllness`](@ref) at that constant rate, as in Lewnard
et al. (2018).
Each illness leads to a test with probability `care_seeking`: a number, a
function of vaccination status, or a function of vaccination status and cause
of illness (`true` for the infection under study, `false` for another cause).
"""
function test_negative_data(
        rng::AbstractRNG, table; vaccinated::Symbol = :vaccinated,
        event_time::Symbol = :event_time, start::Real = 0.0, stop::Real,
        other_illness, care_seeking = 1.0,
        exclude::Union{Nothing, Symbol} = nothing
    )
    stop > start || throw(ArgumentError("stop must be after start"))
    illness = _other_illness(other_illness)
    seeks_care = _care_seeking(care_seeking)
    vaccinated_out, positive = Bool[], Bool[]
    for row in Tables.rows(table)
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        v = Tables.getcolumn(row, vaccinated) === true
        t = Tables.getcolumn(row, event_time)
        if !ismissing(t) && !isnan(t) && start <= t <= stop &&
                rand(rng) < seeks_care(v, true)
            push!(vaccinated_out, v)
            push!(positive, true)
        end
        ill = other_illness_count(illness, rng, row, v, start, stop)
        tested_other = ill > 0 ? rand(rng, Binomial(ill, seeks_care(v, false))) : 0
        append!(vaccinated_out, fill(v, tested_other))
        append!(positive, falses(tested_other))
    end
    return DataFrame(vaccinated = vaccinated_out, test_positive = positive)
end

_care_seeking(p::Real) = (0 <= p <= 1) ? ((_, _) -> p) :
    throw(ArgumentError("care_seeking must be between 0 and 1"))
_care_seeking(f) = hasmethod(f, Tuple{Bool, Bool}) ? f : (v, _) -> f(v)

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

"""
    MantelHaenszelOddsRatio(; strata)

Effectiveness as one minus the Mantel-Haenszel odds ratio of vaccination among
test-positive over test-negative people, pooled over the strata. The interval is
Wald on the log scale, with the variance of Robins, Breslow and Greenland
(1986). `strata` names a column of the data, such as the age group or the
week of the test, in addition to `vaccinated` and `test_positive`. Without
`strata` all rows form one stratum. The estimate is `NaN` when no stratum has
both a vaccinated test-positive and an unvaccinated test-negative person, or both an
unvaccinated test-positive and a vaccinated test-negative person.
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
    (R > 0 && S > 0) || return (NaN, NaN)
    variance = PR / (2 * R^2) + PS_QR / (2 * R * S) + QS / (2 * S^2)
    return (log(R) - log(S), sqrt(variance))
end
