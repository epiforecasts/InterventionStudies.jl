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
