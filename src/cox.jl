"""
    CoxHazardRatio(; strata = nothing, entry = nothing)

Efficacy as one minus the hazard ratio (intervention over control) from a Cox
proportional hazards model with the arm as its only covariate, with a Wald
interval on the log scale. Tied event times are handled with Breslow's
method. This recovers the efficacy of a leaky vaccine when both arms face the
same force of infection at each time, whether or not that force changes over
follow-up.

`strata` names a column of the trial data, such as the community, within which
the baseline hazard may differ: each stratum has its own baseline hazard,
while the hazard ratio is shared. `entry` names a column of the
time each row enters the risk set, for data in which a person contributes
several rows, such as a stepped-wedge trial in which their arm changes; a row
is at risk at times after `entry` up to its `time`. Data with a column called
`entry` raise an `ArgumentError` unless `entry = :entry` is set. For a robust standard error
that allows for correlated outcomes within a cluster, see
[`cox_score_residuals`](@ref), and for a frailty shared within a cluster,
[`cox_frailty_loglikelihood`](@ref).
"""
struct CoxHazardRatio <: AbstractEstimator
    strata::Union{Nothing, Symbol}
    entry::Union{Nothing, Symbol}
end

CoxHazardRatio(;
    strata::Union{Nothing, Symbol} = nothing, entry::Union{Nothing, Symbol} = nothing
) = CoxHazardRatio(strata, entry)

"""
    estimate_effect(estimator::CoxHazardRatio, data; level = 0.95)

Estimate efficacy from trial data with the columns `arm`, `time` and `event`,
as [`trial_data`](@ref) returns them, and any column the estimator names.
Returns a named tuple `(effect, lower, upper)`. When the intervention arm has no
cases, the hazard ratio is zero and the effect 1. When the control arm has no
cases, the effect is `-Inf`. The interval is `NaN` in both, as for
[`AttackRateRatio`](@ref). All three are `NaN` when neither arm has cases.
Cases at times when only one arm is at risk say nothing about the hazard ratio
and count for neither arm here.
"""
function estimate_effect(est::CoxHazardRatio, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    return _effect_interval(log_ratio_se(est, data)..., level)
end

function log_ratio_se(est::CoxHazardRatio, data)
    columns, x, time, event, entry = _cox_columns(data, est.entry)
    isempty(x) && return (NaN, NaN)
    strata = _strata_rows(_groups(columns, est.strata, length(x)))
    sets = reduce(vcat, [_risk_sets(rows, x, entry, time, event) for rows in strata])
    # Only times with both arms at risk inform the hazard ratio. Without a case
    # in one arm at those times the partial likelihood is monotone, and its
    # maximum lies at a log hazard ratio of minus or plus infinity.
    informative = filter(s -> s.at_risk_0 > 0 && s.at_risk_1 > 0, sets)
    cases_x = sum(s -> s.events_x, informative; init = 0)
    cases = sum(s -> s.events, informative; init = 0)
    cases == 0 && return (NaN, NaN)
    cases_x == 0 && return (-Inf, Inf)
    cases_x == cases && return (Inf, Inf)
    beta, information = _cox_fit(sets)
    return (beta, 1 / sqrt(information))
end

"""
    cox_loglikelihood(data; strata = nothing, entry = nothing)

The log partial likelihood of a Cox proportional hazards model with the arm as
its only covariate, as a function of the log hazard ratio (intervention over
control). `data` and the keywords are as for [`CoxHazardRatio`](@ref): the
columns `arm`, `time` and `event`, with `strata` naming a column within which
the baseline hazard may differ and `entry` a column of the time each row
enters the risk set. Tied event times are handled with Breslow's method.

The returned function takes a real number, including the dual numbers of
automatic differentiation. An optimiser can maximise it and a probabilistic
programming language can sample from it, as the documentation page
[Fitting a model to a study](@ref) shows.
"""
function cox_loglikelihood(
        data; strata::Union{Nothing, Symbol} = nothing, entry::Union{Nothing, Symbol} = nothing
    )
    columns, x, time, event, entry_time = _cox_columns(data, entry)
    rows = _strata_rows(_groups(columns, strata, length(x)))
    sets = reduce(vcat, [_risk_sets(r, x, entry_time, time, event) for r in rows])
    return beta -> sum(
        s.events_x * beta - s.events * log(s.at_risk_0 + s.at_risk_1 * exp(beta)) for s in sets;
        init = zero(beta)
    )
end

function _check_entry_named(columns, entry_name)
    (entry_name === nothing && haskey(columns, :entry)) &&
        throw(ArgumentError("the data have a column `entry` but `entry` is not set: pass `entry = :entry`, or drop the column if the rows are at risk from the start"))
    return nothing
end

function _cox_columns(data, entry_name)
    columns = Tables.columntable(data)
    _check_entry_named(columns, entry_name)
    x = _intervention_rows(columns.arm)
    time = Float64.(columns.time)
    event = _yes_no.(columns.event, :event)
    entry = entry_name === nothing ? fill(-Inf, length(x)) :
        Float64.(Tables.getcolumn(columns, entry_name))
    all(entry .< time) ||
        throw(ArgumentError("every row must enter the risk set before its time"))
    return columns, x, time, event, entry
end

_groups(columns, ::Nothing, n) = fill(1, n)
_groups(columns, name::Symbol, n) = collect(Tables.getcolumn(columns, name))

function _strata_rows(strata)
    rows = Dict{eltype(strata), Vector{Int}}()
    for (i, s) in pairs(strata)
        push!(get!(rows, s, Int[]), i)
    end
    return collect(values(rows))
end

# Distinct event times in a stratum, in order, with for each the events in all
# and in the intervention arm, and the rows at risk in each arm: those that entered
# before the time and leave at or after it.
function _risk_sets(rows, x, entry, time, event)
    times = sort!(unique(time[i] for i in rows if event[i]))
    exits = [sort([time[i] for i in rows if x[i] == arm]) for arm in (false, true)]
    entries = [sort([entry[i] for i in rows if x[i] == arm]) for arm in (false, true)]
    at_risk(arm, t) = (length(exits[arm + 1]) - searchsortedfirst(exits[arm + 1], t) + 1) -
        (length(entries[arm + 1]) - searchsortedfirst(entries[arm + 1], t) + 1)
    events = zeros(Int, length(times))
    events_x = zeros(Int, length(times))
    for i in rows
        event[i] || continue
        k = searchsortedfirst(times, time[i])
        events[k] += 1
        events_x[k] += x[i]
    end
    return [
        (
            time = t, events = events[k], events_x = events_x[k],
            at_risk_0 = at_risk(false, t), at_risk_1 = at_risk(true, t),
        ) for (k, t) in pairs(times)
    ]
end

function _cox_fit(sets)
    function score_information(beta)
        u = info = 0.0
        for s in sets
            p = s.at_risk_1 * exp(beta) / (s.at_risk_0 + s.at_risk_1 * exp(beta))
            u += s.events_x - s.events * p
            info += s.events * p * (1 - p)
        end
        return u, info
    end
    # The log partial likelihood is concave in beta, so Newton's method
    # converges; the step is capped to keep the first steps from overshooting.
    beta = 0.0
    for _ in 1:100
        u, info = score_information(beta)
        step = clamp(u / info, -1.0, 1.0)
        beta += step
        abs(step) < 1.0e-10 && break
    end
    return beta, last(score_information(beta))
end

"""
    cox_score_residuals(data; cluster, strata = nothing, entry = nothing)

The score residuals of [LinWei1989](@citet) for the Cox model of
[`cox_loglikelihood`](@ref), summed within each cluster, as a function of the
log hazard ratio. `cluster`
names a column of the unit of randomisation, such as the ring or community;
`data`, `strata` and `entry` are as for [`cox_loglikelihood`](@ref). The function
returns one total per cluster, in order of first appearance. The totals sum to
the score. The robust variance of the log hazard ratio is the sum of their
squares divided by the squared observed information.
"""
function cox_score_residuals(
        data; cluster::Symbol, strata::Union{Nothing, Symbol} = nothing,
        entry::Union{Nothing, Symbol} = nothing
    )
    columns, x, time, event, entry_time = _cox_columns(data, entry)
    rows = _strata_rows(_groups(columns, strata, length(x)))
    sets = [_risk_sets(r, x, entry_time, time, event) for r in rows]
    clusters = _groups(columns, cluster, length(x))
    labels = unique(clusters)
    index = Dict(c => k for (k, c) in enumerate(labels))
    return function (beta::Real)
        residuals = _cox_score_residuals(beta, rows, sets, x, entry_time, time, event)
        totals = zeros(length(labels))
        for (c, r) in zip(clusters, residuals)
            totals[index[c]] += r
        end
        return totals
    end
end

# Score residuals of Lin and Wei (1989), with Breslow's handling of ties, as R's
# survival package computes them for its robust variance. A row is at risk at
# the event times after its entry up to its own time.
function _cox_score_residuals(beta, strata, sets, x, entry, time, event)
    residuals = zeros(length(x))
    risk = exp(beta)
    for (rows, stratum_sets) in zip(strata, sets)
        times = [s.time for s in stratum_sets]
        mean_x = [s.at_risk_1 * risk / (s.at_risk_0 + s.at_risk_1 * risk) for s in stratum_sets]
        increment = [s.events / (s.at_risk_0 + s.at_risk_1 * risk) for s in stratum_sets]
        a = [0.0; cumsum(increment)]
        b = [0.0; cumsum(increment .* mean_x)]
        for i in rows
            last_time = searchsortedlast(times, time[i])
            first_time = searchsortedlast(times, entry[i])
            weight = x[i] ? risk : 1.0
            residuals[i] = -weight * (
                x[i] * (a[last_time + 1] - a[first_time + 1]) -
                    (b[last_time + 1] - b[first_time + 1])
            )
            if event[i]
                residuals[i] += x[i] - mean_x[last_time]
            end
        end
    end
    return residuals
end
