# For each stratum, the distinct event times with the number of events at each,
# and the numbers at risk in each cluster of the stratum and each arm. Clusters
# are numbered from 1 across strata.
function _cluster_risk_sets(strata, x, entry, time, event, cluster)
    return map(strata) do rows
        local_clusters = sort!(unique(cluster[i] for i in rows))
        position = Dict(c => k for (k, c) in pairs(local_clusters))
        times = sort!(unique(time[i] for i in rows if event[i]))
        at_risk = [zeros(length(times), length(local_clusters)) for _ in 1:2]
        events = zeros(length(times))
        for i in rows
            # Rows enter the risk set after `entry` and leave after `time`.
            from = searchsortedlast(times, entry[i]) + 1
            to = searchsortedlast(times, time[i])
            at_risk[x[i] + 1][from:to, position[cluster[i]]] .+= 1
            event[i] && (events[to] += 1)
        end
        (; clusters = local_clusters, times, events, at_risk_0 = at_risk[1], at_risk_1 = at_risk[2])
    end
end

"""
    cox_frailty_loglikelihood(data; cluster, strata = nothing, entry = nothing)

The log partial likelihood of the Cox model of [`cox_loglikelihood`](@ref) with a
frailty for each cluster, conditional on the frailties: a function `ℓ(beta, b)`
of the log hazard ratio `beta` and the log frailties `b`, one for each cluster,
in order of first appearance. A cluster multiplies the hazard by `exp(b[k])`.
`cluster` names the column with the cluster of each row; `data`, `strata` and
`entry` are as for [`cox_loglikelihood`](@ref).

`ℓ.n_clusters` is the number of clusters, `ℓ.clusters` their labels and
`ℓ.events` the number of events in each. `ℓ` takes real numbers, including the
dual numbers of automatic differentiation. With a prior on `b` from
[`log_normal_frailty_logpdf`](@ref) or [`gamma_frailty_logpdf`](@ref), the
frailties can be integrated out, as the documentation page
[Fitting a model to a study](@ref) shows.
"""
function cox_frailty_loglikelihood(
        data; cluster::Symbol, strata::Union{Nothing, Symbol} = nothing,
        entry::Union{Nothing, Symbol} = nothing
    )
    columns, x, time, event, entry_time = _cox_columns(data, entry)
    labels = unique(_groups(columns, cluster, length(x)))
    number = Dict(c => k for (k, c) in pairs(labels))
    clusters = [number[c] for c in _groups(columns, cluster, length(x))]
    rows = _strata_rows(_groups(columns, strata, length(x)))
    sets = _cluster_risk_sets(rows, x, entry_time, time, event, clusters)
    events = zeros(Int, length(labels))
    foreach(i -> events[clusters[i]] += event[i], eachindex(clusters))
    return CoxFrailtyLikelihood(sets, Float64(sum(event .& x)), events, labels, length(labels))
end

struct CoxFrailtyLikelihood{S, C}
    sets::S
    events_x::Float64
    events::Vector{Int}
    clusters::Vector{C}
    n_clusters::Int
end

function (ℓ::CoxFrailtyLikelihood)(beta::Real, b::AbstractVector{<:Real})
    length(b) == ℓ.n_clusters ||
        throw(DimensionMismatch("expected $(ℓ.n_clusters) log frailties, got $(length(b))"))
    total = beta * ℓ.events_x + sum(b[k] * d for (k, d) in pairs(ℓ.events))
    risk = exp(beta)
    for s in ℓ.sets
        weights = (s.at_risk_0 .+ risk .* s.at_risk_1) * exp.(b[s.clusters])
        total -= sum(s.events .* log.(weights))
    end
    return total
end

"""
    log_normal_frailty_logpdf(b, variance)

The log density of the log frailties `b` under a log-normal frailty: each element
of `b` is normally distributed with mean zero and variance `variance`.
"""
log_normal_frailty_logpdf(b::AbstractVector{<:Real}, variance::Real) =
    -sum(abs2, b) / (2 * variance) - length(b) * log(2π * variance) / 2

"""
    gamma_frailty_logpdf(b, variance)

The log density of the log frailties `b` under a gamma frailty: `exp(b[k])` is
gamma distributed with mean 1 and variance `variance`, and the density is that
of `b[k]`, with the Jacobian of the log.
"""
function gamma_frailty_logpdf(b::AbstractVector{<:Real}, variance::Real)
    shape = 1 / variance
    return shape * sum(b .- exp.(b)) + length(b) * (shape * log(shape) - loggamma(shape))
end
