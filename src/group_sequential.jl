"""
    group_sequential(source, design, estimator; analysis_times, planned_events,
                     alpha = 0.05, spending = OBrienFlemingSpending(),
                     level = 0.95, grid = 2001, kwargs...)

Monitor a trial of `design` with interim analyses at the calendar times
`analysis_times`, and stop it at the first analysis whose z-statistic crosses
the boundary of a group-sequential design.

At each analysis time the analysis data are those of [`trial_data`](@ref)
with `analysis_time` set to that time, and `estimator` gives the estimate and,
through [`z_statistic`](@ref), the z-statistic. The information fraction is
the number of cases so far over `planned_events`. The final analysis is the
first at which the cases reach `planned_events`, or the last of
`analysis_times`, and its information fraction is 1. An interim analysis that
adds no cases is skipped. The boundaries come from `spending` as in
[`sequential_boundaries`](@ref), computed from the information fractions
observed. The overall type I error then stays at `alpha` whatever the number
of cases at each analysis (Lan and DeMets). `grid` is the number of
nodes in the numerical integration of the boundaries and must be odd. `source`, `design` and the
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
    isodd(grid) || throw(ArgumentError("grid must be odd"))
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
        z = z_statistic(estimate; level)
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
