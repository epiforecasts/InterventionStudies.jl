"""
    InverseVarianceMeta(estimator; strata)

Efficacy estimated by `estimator` within each stratum, the rows sharing a value
of the column named by `strata` such as the community, and pooled over strata
as a fixed-effect meta-analysis: the log ratios, one minus the efficacy, are
averaged with weights one over their variance. The variance in each stratum is
read from its interval. That interval must be a Wald interval on the log scale,
as it is for every estimator in this package. Strata without a finite estimate
and interval, such as those without cases in an arm, are left out.
"""
struct InverseVarianceMeta{E <: AbstractEstimator} <: AbstractEstimator
    estimator::E
    strata::Symbol
end

InverseVarianceMeta(estimator::AbstractEstimator; strata::Symbol) =
    InverseVarianceMeta(estimator, strata)

"""
    estimate_effect(estimator::InverseVarianceMeta, data; level = 0.95)

Estimate efficacy in each stratum of `data` and pool the estimates. Returns a
named tuple `(effect, lower, upper)`, all `NaN` when no stratum has a finite
estimate and interval.
"""
function estimate_effect(est::InverseVarianceMeta, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    table = DataFrame(data; copycols = false)
    z = quantile(Normal(), (1 + level) / 2)
    weighted, weights = 0.0, 0.0
    for rows in _strata_rows(table[!, est.strata])
        e = estimate_effect(est.estimator, table[rows, :]; level)
        log_ratio = log(1 - e.effect)
        se = (log(1 - e.lower) - log(1 - e.upper)) / (2 * z)
        isfinite(log_ratio) && isfinite(se) && se > 0 || continue
        weighted += log_ratio / se^2
        weights += 1 / se^2
    end
    weights > 0 || return (effect = NaN, lower = NaN, upper = NaN)
    return _effect_interval(weighted / weights, 1 / sqrt(weights), level)
end
