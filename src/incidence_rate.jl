"""
    IncidenceRateRatio(; entry = nothing)

Efficacy as one minus the ratio of incidence rates (intervention over control),
the cases of an arm over its person-time at risk, with a Wald interval on the
log scale. Each row contributes the time from its entry to its `time`; `entry`
names the column of entry times, and without it every row enters at zero.
"""
struct IncidenceRateRatio <: AbstractEstimator
    entry::Union{Nothing, Symbol}
end

IncidenceRateRatio(; entry::Union{Nothing, Symbol} = nothing) = IncidenceRateRatio(entry)

"""
    estimate_effect(estimator::IncidenceRateRatio, data; level = 0.95)

Estimate efficacy from data with the columns `arm`, `time` and `event`, as
[`trial_data`](@ref) returns them. Returns `(effect, lower, upper)`. Arms
without cases follow [`CoxHazardRatio`](@ref): the effect is 1 without cases in
the intervention arm and `-Inf` without cases in the control arm, with a `NaN`
interval, and all three are `NaN` when neither arm has cases.
"""
function estimate_effect(est::IncidenceRateRatio, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    return _effect_interval(log_ratio_se(est, data)..., level)
end

function log_ratio_se(est::IncidenceRateRatio, data)
    columns = Tables.columntable(data)
    time = Float64.(columns.time)
    entry = est.entry === nothing ? zeros(length(time)) :
        Float64.(Tables.getcolumn(columns, est.entry))
    all(entry .< time) ||
        throw(ArgumentError("every row must enter the risk set before its time"))
    event = collect(Bool, columns.event)
    x = [string(a) == "intervention" for a in columns.arm]
    cases(arm) = count(event .& (x .== arm))
    person_time(arm) = sum((time .- entry)[x .== arm]; init = 0.0)
    cases_x, cases_0 = cases(true), cases(false)
    (cases_x + cases_0 == 0 || person_time(true) == 0 || person_time(false) == 0) &&
        return (NaN, NaN)
    cases_x == 0 && return (-Inf, Inf)
    cases_0 == 0 && return (Inf, Inf)
    log_ratio = log(cases_x / person_time(true)) - log(cases_0 / person_time(false))
    return (log_ratio, sqrt(1 / cases_x + 1 / cases_0))
end
