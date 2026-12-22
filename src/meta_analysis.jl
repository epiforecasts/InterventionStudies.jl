"""
    InverseVarianceMeta(estimator; strata)

Efficacy estimated by `estimator` within each stratum, the rows sharing a value
of the column named by `strata` such as the community, and pooled over strata
as a fixed-effect meta-analysis: the log ratios, one minus the efficacy, are
averaged with weights one over their variance. The log ratio and its standard
error in each stratum come from [`log_ratio_se`](@ref), so only estimators with
a method of it can be pooled. [`ScoreAttackRateRatio`](@ref) cannot, as its
score interval is asymmetric and gives no standard error, and pooling it throws
an `ArgumentError`; use [`AttackRateRatio`](@ref) instead. Strata without a finite estimate and standard error, such
as those without cases in an arm, are left out, and so are strata whose
standard error is zero up to rounding, such as clusters that all have the same
risk, as they give no estimate of their variance.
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
estimate and standard error.
"""
function estimate_effect(est::InverseVarianceMeta, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    return _effect_interval(log_ratio_se(est, data)..., level)
end

function log_ratio_se(est::InverseVarianceMeta, data)
    table = DataFrame(data; copycols = false)
    weighted, weights = 0.0, 0.0
    for rows in _strata_rows(table[!, est.strata])
        log_ratio, se = log_ratio_se(est.estimator, table[rows, :])
        # A standard error of zero can come out as rounding error, which would
        # give the stratum all the weight.
        isfinite(log_ratio) && isfinite(se) && se > sqrt(eps(Float64)) || continue
        weighted += log_ratio / se^2
        weights += 1 / se^2
    end
    weights > 0 || return (NaN, NaN)
    return (weighted / weights, 1 / sqrt(weights))
end
