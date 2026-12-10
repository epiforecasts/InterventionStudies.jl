"""
    test_negative_data(rng, table; vaccinated = :vaccinated,
                       event_time = :event_time, start = 0.0, stop,
                       other_illness_rate, care_seeking = 1.0,
                       exclude = nothing)

The data of a test-negative study: one row per illness tested between `start`
and `stop`, with the columns `vaccinated` and `test_positive`.

`table` has one row per person in the population, in any form Tables.jl reads.
`vaccinated` names the column that is `true` for vaccinated people, and
`event_time` the time of illness with the infection under study (`missing` or
`NaN` for none). Illness from other causes, which tests negative, is drawn for
each person at the constant rate `other_illness_rate` per unit time, whatever
their infection status, as in Lewnard et al. (2018). Each illness leads to a
test with probability `care_seeking`: a number, a function of whether the
person is vaccinated, or a function of whether the person is vaccinated and
whether the illness is the infection under study (`true`) or from another
cause (`false`). The last allows care-seeking that differs between cases and
controls.
"""
function test_negative_data(
        rng::AbstractRNG, table; vaccinated::Symbol = :vaccinated,
        event_time::Symbol = :event_time, start::Real = 0.0, stop::Real,
        other_illness_rate::Real, care_seeking = 1.0,
        exclude::Union{Nothing, Symbol} = nothing
    )
    stop > start || throw(ArgumentError("stop must be after start"))
    other_illness_rate >= 0 ||
        throw(ArgumentError("other_illness_rate must not be negative"))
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
        rate = other_illness_rate * seeks_care(v, false) * (stop - start)
        tested_other = rand(rng, Poisson(rate))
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

function estimate_effect(::TestNegativeOddsRatio, data; level::Real = 0.95)
    columns = Tables.columntable(data)
    v, pos = collect(Bool, columns.vaccinated), collect(Bool, columns.test_positive)
    a, b = count(v .& pos), count(v .& .!pos)
    c, d = count(.!v .& pos), count(.!v .& .!pos)
    log_ratio = log(a) + log(d) - log(b) - log(c)
    se = sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return _effect_interval(log_ratio, se, level)
end
