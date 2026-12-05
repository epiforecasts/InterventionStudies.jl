"""
    CoxHazardRatio(; strata = nothing, cluster = nothing)

Efficacy as one minus the hazard ratio (vaccine over control) from a Cox
proportional hazards model with the arm as its only covariate, with a Wald
interval on the log scale. Tied event times are handled with Breslow's
method. This recovers the efficacy of a leaky vaccine when both arms face the
same force of infection at each time, whether or not that force changes over
follow-up.

`strata` names a column of the trial data, such as the community, within which
the baseline hazard may differ: each stratum has its own baseline hazard,
while the hazard ratio is shared. `cluster` names a column of the unit of
randomisation, such as the ring or community, and replaces the model-based
standard error with the robust one of Lin and Wei, summed over clusters, which
allows for correlated outcomes within a cluster.
"""
struct CoxHazardRatio <: AbstractEstimator
    strata::Union{Nothing, Symbol}
    cluster::Union{Nothing, Symbol}
end

CoxHazardRatio(; strata::Union{Nothing, Symbol} = nothing, cluster::Union{Nothing, Symbol} = nothing) =
    CoxHazardRatio(strata, cluster)

"""
    estimate_effect(estimator::CoxHazardRatio, data; level = 0.95)

Estimate efficacy from trial data with the columns `arm`, `time` and `event`,
as [`trial_data`](@ref) returns them, and any column the estimator names.
Returns a named tuple `(effect, lower, upper)`. All three are `NaN` when either
arm has no cases.
"""
function estimate_effect(est::CoxHazardRatio, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    columns = Tables.columntable(data)
    x = [string(a) == "vaccine" for a in columns.arm]
    time = Float64.(columns.time)
    event = collect(Bool, columns.event)
    if !any(event .& x) || !any(event .& .!x)
        return (effect = NaN, lower = NaN, upper = NaN)
    end
    strata = _groups(columns, est.strata, length(x))
    beta, information = _cox_fit(x, time, event, strata)
    se = if est.cluster === nothing
        1 / sqrt(information)
    else
        residuals = _cox_score_residuals(beta, x, time, event, strata)
        clusters = _groups(columns, est.cluster, length(x))
        totals = Dict{eltype(clusters), Float64}()
        for (c, r) in zip(clusters, residuals)
            totals[c] = get(totals, c, 0.0) + r
        end
        sqrt(sum(abs2, values(totals))) / information
    end
    return _effect_interval(beta, se, level)
end

_groups(columns, ::Nothing, n) = fill(1, n)
_groups(columns, name::Symbol, n) = collect(Tables.getcolumn(columns, name))

# The rows of each stratum ordered by time, latest first, so that a running
# sum over the rows gives the risk set at each time.
function _strata_rows(time, strata)
    rows = Dict{eltype(strata), Vector{Int}}()
    for (i, s) in pairs(strata)
        push!(get!(rows, s, Int[]), i)
    end
    return [sort(r; by = i -> time[i], rev = true) for r in values(rows)]
end

# Distinct event times in a stratum with, for each, the events in all and in
# the vaccine arm, and the people at risk in each arm.
function _risk_sets(rows, x, time, event)
    sets = NamedTuple{
        (:time, :events, :events_x, :at_risk_0, :at_risk_1),
        Tuple{Float64, Int, Int, Int, Int},
    }[]
    n0 = n1 = 0
    k = 1
    while k <= length(rows)
        t = time[rows[k]]
        d = d1 = 0
        while k <= length(rows) && time[rows[k]] == t
            i = rows[k]
            x[i] ? (n1 += 1) : (n0 += 1)
            d += event[i]
            d1 += event[i] & x[i]
            k += 1
        end
        d > 0 && push!(sets, (time = t, events = d, events_x = d1, at_risk_0 = n0, at_risk_1 = n1))
    end
    return reverse!(sets)
end

function _cox_fit(x, time, event, strata)
    sets = reduce(vcat, [_risk_sets(r, x, time, event) for r in _strata_rows(time, strata)])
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

# Score residuals of Lin and Wei (1989), with Breslow's handling of ties, as R's
# survival package computes them for its robust variance.
function _cox_score_residuals(beta, x, time, event, strata)
    residuals = zeros(length(x))
    risk = exp(beta)
    for rows in _strata_rows(time, strata)
        sets = _risk_sets(rows, x, time, event)
        times = [s.time for s in sets]
        mean_x = [s.at_risk_1 * risk / (s.at_risk_0 + s.at_risk_1 * risk) for s in sets]
        increment = [s.events / (s.at_risk_0 + s.at_risk_1 * risk) for s in sets]
        a = cumsum(increment)
        b = cumsum(increment .* mean_x)
        for i in rows
            k = searchsortedlast(times, time[i])
            k == 0 && continue
            weight = x[i] ? risk : 1.0
            residuals[i] = -weight * (x[i] * a[k] - b[k])
            if event[i]
                residuals[i] += x[i] - mean_x[k]
            end
        end
    end
    return residuals
end
