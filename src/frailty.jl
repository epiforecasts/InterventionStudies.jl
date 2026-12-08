"""
    AbstractFrailty

A random effect shared by the rows of a cluster in a [`CoxHazardRatio`](@ref)
model. A subtype has a field `cluster`, the column with the cluster of each
row, and a method of [`fit_frailty`](@ref).
"""
abstract type AbstractFrailty end

"""
    LogNormalFrailty(cluster; variance_bounds = (1.0e-6, 100.0))

A log-normal frailty shared by the rows with the same value in the column
`cluster`: a random intercept on the log hazard, normally distributed with a
variance estimated from the data. For a given variance, the log hazard ratio
and the random intercepts maximise the penalised partial likelihood. The
variance maximises the Laplace approximation of the likelihood with the random
intercepts integrated out (Ripatti and Palmgren, 2000), as in the R package
coxme, and is searched for within `variance_bounds`. The standard error of the
log hazard ratio comes from the penalised information.
"""
struct LogNormalFrailty <: AbstractFrailty
    cluster::Symbol
    variance_bounds::Tuple{Float64, Float64}
    function LogNormalFrailty(cluster, variance_bounds)
        0 < first(variance_bounds) < last(variance_bounds) ||
            throw(ArgumentError("variance_bounds must be positive and increasing"))
        return new(cluster, variance_bounds)
    end
end

LogNormalFrailty(cluster::Symbol; variance_bounds = (1.0e-6, 100.0)) =
    LogNormalFrailty(cluster, Float64.(variance_bounds))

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

# The penalised log partial likelihood with Breslow's handling of ties, its
# gradient in (beta, b) and the information without the penalty.
function _penalised_partial_likelihood(theta, variance, sets, event_x, event_cluster)
    beta, b = theta[1], view(theta, 2:length(theta))
    n = length(theta)
    loglik = beta * event_x + sum(b .* event_cluster)
    gradient = [event_x; event_cluster]
    information = zeros(n, n)
    for s in sets, k in eachindex(s.times)
        d = s.events[k]
        d == 0 && continue
        cluster_risk = exp.(b[s.clusters])
        w0 = s.at_risk_0[k, :] .* cluster_risk
        w1 = s.at_risk_1[k, :] .* cluster_risk .* exp(beta)
        w = w0 .+ w1
        total, treated = sum(w), sum(w1)
        loglik -= d * log(total)
        gradient[1] -= d * treated / total
        index = s.clusters .+ 1
        gradient[index] .-= d .* w ./ total
        information[1, 1] += d * (treated / total - (treated / total)^2)
        information[1, index] .+= d .* (w1 ./ total .- treated .* w ./ total^2)
        information[index, index] .-= d .* (w * w') ./ total^2
        for (j, i) in pairs(index)
            information[i, i] += d * w[j] / total
        end
    end
    information[2:end, 1] .= information[1, 2:end]
    loglik -= sum(abs2, b) / (2 * variance)
    gradient[2:end] .-= b ./ variance
    return loglik, gradient, information
end

function _penalised_fit!(theta, variance, sets, event_x, event_cluster)
    penalty = Diagonal([0.0; fill(1 / variance, length(theta) - 1)])
    value, gradient, information = _penalised_partial_likelihood(theta, variance, sets, event_x, event_cluster)
    for _ in 1:100
        step = Symmetric(information + penalty) \ gradient
        # Newton steps converge on the concave penalised likelihood. A step that
        # lowers it is halved until it does not.
        candidate = theta .+ step
        new_value, new_gradient, new_information = _penalised_partial_likelihood(
            candidate, variance, sets, event_x, event_cluster
        )
        halvings = 0
        while new_value < value - 1.0e-12 && halvings < 30
            step ./= 2
            candidate = theta .+ step
            new_value, new_gradient, new_information = _penalised_partial_likelihood(
                candidate, variance, sets, event_x, event_cluster
            )
            halvings += 1
        end
        theta .= candidate
        value, gradient, information = new_value, new_gradient, new_information
        maximum(abs, step) < 1.0e-10 && break
    end
    return value, information + penalty
end

# The Laplace approximation of the log likelihood with the random intercepts
# integrated out, at the penalised maximum for this variance.
function _laplace(theta, variance, sets, event_x, event_cluster)
    value, information = _penalised_fit!(theta, variance, sets, event_x, event_cluster)
    clusters = information[2:end, 2:end]
    return value - logdet(Symmetric(variance .* clusters)) / 2, information
end

"""
    fit_frailty(frailty, strata, x, entry, time, event, cluster)

Fit a Cox model with the frailty `frailty`. `strata` is a vector of the row
indices in each stratum, `x` is `true` for rows in the intervention arm, and
`entry`, `time`, `event` and `cluster` give the entry time, the exit time,
whether the row ends in an event, and the cluster of each row. A row is at risk
at times after its entry up to its exit. Returns a named tuple with at least
the log hazard ratio `beta` and its standard error `se`.
"""
function fit_frailty(f::LogNormalFrailty, strata, x, entry, time, event, cluster)
    names = unique(cluster)
    number = Dict(c => k for (k, c) in pairs(names))
    cluster = [number[c] for c in cluster]
    sets = _cluster_risk_sets(strata, x, entry, time, event, cluster)
    event_x = Float64(sum(event .& x))
    event_cluster = zeros(length(names))
    for i in eachindex(cluster)
        event[i] && (event_cluster[cluster[i]] += 1)
    end
    theta = zeros(length(names) + 1)
    objective(log_variance) = -first(_laplace(theta, exp(log_variance), sets, event_x, event_cluster))
    log_variance = _golden_section(objective, log.(f.variance_bounds)...)
    loglik, information = _laplace(theta, exp(log_variance), sets, event_x, event_cluster)
    # The variance and the integrated log likelihood are returned for checking
    # the fit against other software.
    return (
        beta = theta[1], se = sqrt(inv(Symmetric(information))[1, 1]),
        variance = exp(log_variance), loglik = loglik,
    )
end

# Minimum of a unimodal function on [lower, upper].
function _golden_section(f, lower, upper; tolerance = 1.0e-8)
    ratio = (sqrt(5) - 1) / 2
    a, b = lower, upper
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tolerance
        if fc < fd
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = f(c)
        else
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = f(d)
        end
    end
    return (a + b) / 2
end
