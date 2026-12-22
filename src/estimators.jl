"""
    AbstractEstimator

Supertype of the estimators of intervention effects. A new estimator
subtypes it and adds a method of [`estimate_effect`](@ref).
"""
abstract type AbstractEstimator end

"""
    AttackRateRatio()

Efficacy as one minus the ratio of attack rates (intervention over control), with
a Wald interval on the log scale. This recovers the efficacy of an
all-or-nothing vaccine. For a leaky vaccine it is smaller than the reduction
in the hazard of infection, and more so the higher the attack rate.
"""
struct AttackRateRatio <: AbstractEstimator end

"""
    CumulativeHazardRatio()

Efficacy as one minus the ratio of cumulative hazards, `log(1 - a)` for an
attack rate `a`, intervention over control, with a delta-method interval. When
everyone in the population faces the same force of infection over follow-up,
this recovers the efficacy of a leaky vaccine.
"""
struct CumulativeHazardRatio <: AbstractEstimator end

"""
    IncidenceRateRatio(; entry = nothing)

Efficacy as one minus the ratio of incidence rates, cases over person-time at
risk, intervention over control, with a Wald interval on the log scale from
the Poisson variance of the case counts. Under a constant hazard this recovers
the efficacy of a leaky vaccine at any length of follow-up. For an
all-or-nothing vaccine it exceeds the protected proportion, increasingly with
the length of follow-up: the protected stay in the denominator while the
unprotected become cases.

The data have the columns `arm`, `time` and `event`, as [`trial_data`](@ref)
returns them, and each row is at risk from the start of follow-up to its
`time`. `entry` names a column of the time each row enters the risk set, for
data in which follow-up starts at different times; a row is then at risk from
`entry` to `time`. When the intervention arm has no cases the effect is 1,
and when the control arm has none it is `-Inf`. The interval is `NaN` in both,
as for [`AttackRateRatio`](@ref). All three are `NaN` when neither arm has
cases.
"""
struct IncidenceRateRatio <: AbstractEstimator
    entry::Union{Nothing, Symbol}
end

IncidenceRateRatio(; entry::Union{Nothing, Symbol} = nothing) = IncidenceRateRatio(entry)

"""
    ScoreAttackRateRatio()

Efficacy as one minus the ratio of attack rates (intervention over control),
as [`AttackRateRatio`](@ref), with the score interval of [Koopman1984](@citet): the
ratios at which the Pearson chi-squared statistic of the two arms, with the
risks estimated under that ratio, stays within the quantile of `level`.

The estimate is that of [`AttackRateRatio`](@ref): 1 when the intervention
arm has no cases and `-Inf` when the control arm has none. Unlike the Wald
interval, the score interval stays defined when one arm has no cases, which is
common in a small trial or one during a declining epidemic: its upper bound is
then 1, or its lower bound `-Inf`. All three are
`NaN` when neither arm has cases or an arm has no participants.
"""
struct ScoreAttackRateRatio <: AbstractEstimator end

"""
    estimate_effect(estimator, counts::ArmCounts; level = 0.95)

Estimate efficacy from the cases and participants of each arm. Returns a named
tuple `(effect, lower, upper)`, with the interval at `level`. The interval of
[`AttackRateRatio`](@ref) and [`CumulativeHazardRatio`](@ref) is `NaN` when an
arm has no cases, and that of [`CumulativeHazardRatio`](@ref) also when every
participant in an arm is a case. [`ScoreAttackRateRatio`](@ref) gives an
interval in both.
"""
function estimate_effect end

"""
    estimate_effect(estimator::Union{AttackRateRatio, CumulativeHazardRatio, ScoreAttackRateRatio}, data; level = 0.95)

Estimate efficacy from analysis data with the columns `arm` and `event`, as
[`trial_data`](@ref) returns, by counting the cases and participants of each
arm.
"""
function estimate_effect(
        est::Union{AttackRateRatio, CumulativeHazardRatio, ScoreAttackRateRatio}, data;
        level::Real = 0.95
    )
    return estimate_effect(est, _data_counts(data); level)
end

function estimate_effect(
        est::Union{AttackRateRatio, CumulativeHazardRatio}, c::ArmCounts; level::Real = 0.95
    )
    return _effect_interval(log_ratio_se(est, c)..., level)
end

function estimate_effect(::ScoreAttackRateRatio, c::ArmCounts; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    x1, n1, x2, n2 = c.cases_intervention, c.n_intervention, c.cases_control, c.n_control
    (x1 + x2 == 0 || n1 == 0 || n2 == 0) && return (effect = NaN, lower = NaN, upper = NaN)
    ratio = (x1 / n1) / (x2 / n2)
    critical = quantile(Normal(), (1 + level) / 2)^2
    outside(θ) = _koopman_chisq(θ, x1, n1, x2, n2) > critical
    # With no cases in one arm the estimate is 0 or `Inf`, and the search for
    # the other bound starts from half a case in that arm. At a low level that
    # ratio can lie outside the interval, so it moves towards the estimate,
    # where the statistic goes to 0, until it is inside.
    start = (max(x1, 0.5) / n1) / (max(x2, 0.5) / n2)
    if x1 == 0 || x2 == 0
        towards_estimate = x1 == 0 ? 0.5 : 2.0
        while outside(start)
            start *= towards_estimate
        end
    end
    lower_ratio = x1 == 0 ? 0.0 : _score_bound(outside, start, 0.5)
    upper_ratio = x2 == 0 ? Inf : _score_bound(outside, start, 2.0)
    return (effect = 1 - ratio, lower = 1 - upper_ratio, upper = 1 - lower_ratio)
end

# The Pearson chi-squared statistic of Koopman (1984) at the ratio of risks
# `θ`, with the risk of the control arm estimated under that ratio: the smaller
# root of the quadratic from the score equation of the constrained likelihood.
function _koopman_chisq(θ, x1, n1, x2, n2)
    a = θ * (n1 + n2)
    b = θ * (n1 + x2) + x1 + n2
    p2 = (b - sqrt(max(b^2 - 4a * (x1 + x2), 0.0))) / (2a)
    p1 = θ * p2
    # With no cases or only cases in an arm, the term is written so that it
    # stays finite as the constrained risk reaches 0 or 1.
    term(x, n, p) = x == n ? n * (1 - p) / p :
        x == 0 ? n * p / (1 - p) : (x - n * p)^2 / (n * p * (1 - p))
    return term(x1, n1, p1) + term(x2, n2, p2)
end

# The ratio at which `outside` turns true, searched from `estimate` outwards by
# the factor `step` and then by bisection on the log scale.
function _score_bound(outside, estimate, step)
    inner, outer = estimate, estimate * step
    while !outside(outer)
        inner, outer = outer, outer * step
    end
    for _ in 1:200
        middle = sqrt(inner * outer)
        outside(middle) ? (outer = middle) : (inner = middle)
        abs(log(outer / inner)) < 1.0e-12 && break
    end
    return sqrt(inner * outer)
end

"""
    log_ratio_se(estimator, data) -> (log_ratio, se)

The estimate of `estimator` on `data` as the log of the ratio of intervention
over control, with its standard error, for pooling estimates as
[`InverseVarianceMeta`](@ref) does. With [`AttackRateRatio`](@ref),
[`IncidenceRateRatio`](@ref) or [`CoxHazardRatio`](@ref), an arm without
cases gives a log ratio of `-Inf` (the intervention arm) or `Inf` (the control
arm) and an infinite standard error. The log ratio is `NaN` where the data give no estimate, such as when
neither arm has cases. Its standard error is then `NaN` or infinite. Test
both with `isfinite` before using them. A standard error of zero, up to
rounding, is also `NaN`, and the interval is then `NaN`. An estimator written outside the
package defines a method to be pooled; without one,
[`InverseVarianceMeta`](@ref) throws an `ArgumentError`.
"""
function log_ratio_se(estimator::AbstractEstimator, data)
    throw(ArgumentError("$(typeof(estimator)) does not give a log ratio and standard error"))
end

log_ratio_se(est::Union{AttackRateRatio, CumulativeHazardRatio}, data) =
    log_ratio_se(est, _data_counts(data))

function log_ratio_se(::AttackRateRatio, c::ArmCounts)
    log_ratio = log(c.cases_intervention / c.n_intervention) - log(c.cases_control / c.n_control)
    se = sqrt(1 / c.cases_intervention - 1 / c.n_intervention + 1 / c.cases_control - 1 / c.n_control)
    return (log_ratio, _nonzero_se(se))
end

function log_ratio_se(::CumulativeHazardRatio, c::ArmCounts)
    log_hazard(cases, n) = log(-log1p(-cases / n))
    # Delta method for log(-log(1 - p)) with p estimated from n trials.
    function var_log_hazard(cases, n)
        p = cases / n
        return p / ((1 - p) * n * log1p(-p)^2)
    end
    log_ratio = log_hazard(c.cases_intervention, c.n_intervention) -
        log_hazard(c.cases_control, c.n_control)
    se = sqrt(
        var_log_hazard(c.cases_intervention, c.n_intervention) +
            var_log_hazard(c.cases_control, c.n_control)
    )
    return (log_ratio, _nonzero_se(se))
end

# A standard error of zero, up to rounding, means the data show no uncertainty
# at all, which an estimate cannot claim; it becomes `NaN`.
_nonzero_se(se) = se > sqrt(eps(Float64)) ? se : NaN

function _effect_interval(log_ratio, se, level)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    z = quantile(Normal(), (1 + level) / 2)
    defined = isfinite(log_ratio) && isfinite(se)
    lower = defined ? 1 - exp(log_ratio + z * se) : NaN
    upper = defined ? 1 - exp(log_ratio - z * se) : NaN
    return (effect = 1 - exp(log_ratio), lower = lower, upper = upper)
end

estimate_effect(est::IncidenceRateRatio, data; level::Real = 0.95) =
    _effect_interval(log_ratio_se(est, data)..., level)

function log_ratio_se(est::IncidenceRateRatio, data)
    columns = Tables.columntable(data)
    x = _intervention_rows(columns.arm)
    time = Float64.(columns.time)
    event = collect(Bool, columns.event)
    entry = est.entry === nothing ? zeros(length(x)) :
        Float64.(Tables.getcolumn(columns, est.entry))
    all(entry .<= time) ||
        throw(ArgumentError("every row must enter the risk set no later than its time"))
    cases(arm) = count(event .& (x .== arm))
    person_time(arm) = sum(time[x .== arm] .- entry[x .== arm]; init = 0.0)
    log_ratio = log(cases(true) / person_time(true)) - log(cases(false) / person_time(false))
    se = sqrt(1 / cases(true) + 1 / cases(false))
    return (log_ratio, se)
end
