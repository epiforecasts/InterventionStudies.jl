"""
    group_sequential(source, design, estimator; analysis_times, planned_events,
                     alpha = 0.05, spending = OBrienFlemingSpending(),
                     level = 0.95, grid = 2001, kwargs...)

Monitor a trial of `design` with interim analyses at the calendar times
`analysis_times`, and stop it at the first analysis whose z-statistic crosses
the boundary of a group-sequential design.

At each analysis time the analysis data are those of [`trial_data`](@ref)
with `analysis_time` set to that time, and `estimator` gives the estimate and,
through `InterventionStudies.test_statistic`, the z-statistic. The information fraction is
the number of cases so far over `planned_events`. The final analysis is the
first at which the cases reach `planned_events`, or the last of
`analysis_times`, and its information fraction is 1. An interim analysis that
adds no cases is skipped. The boundaries come from `spending` as in
[`sequential_boundaries`](@ref), computed from the information fractions
observed. The overall type I error then stays at `alpha` whatever the number
of cases at each analysis (Lan and DeMets). `grid` is the number of
points in the numerical integration of the boundaries. `source`, `design` and the
other keywords are as for [`trial_data`](@ref).

Returns a named tuple with `rejected` (whether a boundary was crossed),
`look` and `time` (the analysis at which the trial stopped), `estimate` (the
estimate there, with its interval at `level`, not adjusted for the interim
analyses) and `looks`, a `DataFrame` with one row per analysis held.
"""
function group_sequential(
        source, design::AbstractDesign, estimator::AbstractEstimator;
        analysis_times::AbstractVector{<:Real}, planned_events::Real,
        alpha::Real = 0.05, spending::AbstractSpending = OBrienFlemingSpending(),
        level::Real = 0.95, grid::Integer = 2001, kwargs...
    )
    planned_events > 0 || throw(ArgumentError("planned_events must be positive"))
    (!isempty(analysis_times) && issorted(analysis_times) && allunique(analysis_times)) ||
        throw(ArgumentError("analysis_times must increase strictly"))
    looks = DataFrame(
        time = Float64[], events = Int[], information = Float64[], z = Float64[],
        boundary = Float64[], effect = Float64[], lower = Float64[], upper = Float64[]
    )
    estimate = (effect = NaN, lower = NaN, upper = NaN)
    for (k, time) in enumerate(analysis_times)
        data = trial_data(source, design; analysis_time = time, kwargs...)
        events = count(data.event)
        final = k == length(analysis_times) || events >= planned_events
        information = final ? 1.0 : events / planned_events
        previous = isempty(looks) ? 0.0 : last(looks.information)
        (final || (events > 0 && information > previous)) || continue
        estimate = estimate_effect(estimator, data; level)
        z = test_statistic(estimator, data)
        t = [looks.information; information]
        boundary = last(_spending_boundaries(t, alpha, spending, grid))
        push!(looks, (time, events, information, z, boundary, estimate...))
        crossed = isfinite(z) && abs(z) >= boundary
        (crossed || final) &&
            return (rejected = crossed, look = size(looks, 1), time = Float64(time), estimate, looks)
    end
    # The loop returns at the last analysis time, which is always final.
    return error("unreachable")
end

"""
    test_statistic(estimator, data) -> z

The z-statistic that [`group_sequential`](@ref) compares with its boundaries:
negative when the intervention protects, and approximately standard normal
under no effect. The default is the log ratio over its standard error from
[`log_ratio_se`](@ref). It is `NaN` when neither arm has cases, and an
`ArgumentError` when an arm has cases but the statistic is undefined, as for an
arm without cases under [`AttackRateRatio`](@ref). [`ScoreAttackRateRatio`](@ref)
uses its score statistic, which is defined when an arm has no cases.
[`ClusterRiskRatio`](@ref) converts its t statistic to the z-value with the same
p-value. An estimator written outside the package defines a method of this, or
`log_ratio_se`.
"""
function test_statistic(estimator::AbstractEstimator, data)
    log_ratio, se = log_ratio_se(estimator, data)
    return _checked_statistic(log_ratio / se, estimator, data)
end

# Undefined with cases in the data is an error: a `NaN` would stop the trial
# from ever crossing a boundary without saying so.
function _checked_statistic(z, estimator, data)
    (isnan(z) && any(Tables.getcolumn(data, :event))) &&
        throw(
        ArgumentError(
            "the test statistic of $(typeof(estimator)) is undefined for these data; " *
                "ScoreAttackRateRatio has a statistic when an arm has no cases"
        )
    )
    return z
end

function test_statistic(::ScoreAttackRateRatio, data)
    c = _data_counts(data)
    x1, n1, x2, n2 = c.cases_intervention, c.n_intervention, c.cases_control, c.n_control
    (x1 + x2 == 0 || n1 == 0 || n2 == 0) && return NaN
    ratio = (x1 / n1) / (x2 / n2)
    return sign(log(ratio)) * sqrt(_koopman_chisq(1.0, x1, n1, x2, n2))
end

function test_statistic(estimator::ClusterRiskRatio, data)
    intervention, control = _cluster_risks(data)
    (length(intervention) >= 2 && length(control) >= 2) ||
        throw(ArgumentError("each arm needs at least two clusters"))
    log_ratio, se = _cluster_log_ratio_se(intervention, control)
    t = log_ratio / se
    isnan(t) && return _checked_statistic(t, estimator, data)
    # The normal quantile with the tail probability of the t statistic.
    tail = logccdf(TDist(length(intervention) + length(control) - 2), abs(t))
    return sign(t) * invlogccdf(Normal(), tail)
end
