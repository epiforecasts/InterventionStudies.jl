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
    estimate_effect(estimator, counts::ArmCounts; level = 0.95)

Estimate efficacy from the cases and participants of each arm. Returns a named
tuple `(effect, lower, upper)`, with the interval at `level`. The interval is
`NaN` when an arm has no cases, and for [`CumulativeHazardRatio`](@ref) also
when every participant in an arm is a case.
"""
function estimate_effect end

"""
    estimate_effect(estimator::Union{AttackRateRatio, CumulativeHazardRatio}, data; level = 0.95)

Estimate efficacy from analysis data with the columns `arm` and `event`, as
[`trial_data`](@ref) returns, by counting the cases and participants of each
arm.
"""
function estimate_effect(
        est::Union{AttackRateRatio, CumulativeHazardRatio}, data; level::Real = 0.95
    )
    return estimate_effect(est, arm_counts(data; outcome = :event); level)
end

function estimate_effect(::AttackRateRatio, c::ArmCounts; level::Real = 0.95)
    return _effect_interval(_log_attack_rate_ratio(c)..., level)
end

# The log ratio of attack rates, intervention over control, and its standard
# error from the binomial variance of each attack rate.
function _log_attack_rate_ratio(c::ArmCounts)
    log_ratio = log(c.cases_intervention / c.n_intervention) - log(c.cases_control / c.n_control)
    se = sqrt(1 / c.cases_intervention - 1 / c.n_intervention + 1 / c.cases_control - 1 / c.n_control)
    return log_ratio, se
end

function estimate_effect(::CumulativeHazardRatio, c::ArmCounts; level::Real = 0.95)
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
    return _effect_interval(log_ratio, se, level)
end

function _effect_interval(log_ratio, se, level)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    z = quantile(Normal(), (1 + level) / 2)
    defined = isfinite(log_ratio) && isfinite(se)
    lower = defined ? 1 - exp(log_ratio + z * se) : NaN
    upper = defined ? 1 - exp(log_ratio - z * se) : NaN
    return (effect = 1 - exp(log_ratio), lower = lower, upper = upper)
end
