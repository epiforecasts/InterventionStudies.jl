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

"""
    GammaFrailty(cluster; variance_bounds = (1.0e-6, 100.0))

A gamma frailty shared by the rows with the same value in the column
`cluster`: each cluster multiplies the hazard by a frailty drawn from a gamma
distribution with mean 1 and a variance estimated from the data. For a given
variance, the log hazard ratio and the log frailties maximise the partial
likelihood penalised by the gamma density. This maximum is also the estimate
of the EM algorithm. The variance maximises the likelihood with the frailties integrated
out exactly (Therneau, Grambsch and Pankratz, 2003), as in `frailty` of the R
package survival, and is searched for within `variance_bounds`. The standard
error of the log hazard ratio comes from the inverse of the penalised
information. `coxph` in R keeps only the diagonal of the block of the
information for the frailties, and its standard errors differ slightly.
"""
struct GammaFrailty <: AbstractFrailty
    cluster::Symbol
    variance_bounds::Tuple{Float64, Float64}
    function GammaFrailty(cluster, variance_bounds)
        0 < first(variance_bounds) < last(variance_bounds) ||
            throw(ArgumentError("variance_bounds must be positive and increasing"))
        return new(cluster, variance_bounds)
    end
end

GammaFrailty(cluster::Symbol; variance_bounds = (1.0e-6, 100.0)) =
    GammaFrailty(cluster, Float64.(variance_bounds))

# The log partial likelihood with Breslow's handling of ties, with `b` the log
# frailty of each cluster, and its gradient and information in (beta, b).
function _partial_likelihood(theta, sets, event_x, event_cluster)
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
    return loglik, gradient, information
end

# The log density of the log frailties `b` up to a constant, as a penalty with
# its gradient and the diagonal of its information.
function _penalty(::LogNormalFrailty, b, variance)
    return -sum(abs2, b) / (2 * variance), -b ./ variance, fill(1 / variance, length(b))
end

function _penalty(::GammaFrailty, b, variance)
    shape = 1 / variance
    return shape * sum(b .- exp.(b)), shape .* (1 .- exp.(b)), shape .* exp.(b)
end

function _penalised(frailty, theta, variance, sets, event_x, event_cluster)
    loglik, gradient, information = _partial_likelihood(theta, sets, event_x, event_cluster)
    value, slope, curvature = _penalty(frailty, view(theta, 2:length(theta)), variance)
    gradient[2:end] .+= slope
    for (i, c) in pairs(curvature)
        information[i + 1, i + 1] += c
    end
    return loglik + value, gradient, information, loglik
end

# Maximises the penalised partial likelihood in place, from the current
# `theta`, and returns the penalised and unpenalised log likelihood at the
# maximum with the penalised information.
function _penalised_fit!(frailty, theta, variance, sets, event_x, event_cluster)
    fit = _penalised(frailty, theta, variance, sets, event_x, event_cluster)
    for _ in 1:100
        step = Symmetric(fit[3]) \ fit[2]
        # Newton steps converge on the concave penalised likelihood. A step that
        # lowers it is halved until it does not.
        candidate = theta .+ step
        new_fit = _penalised(frailty, candidate, variance, sets, event_x, event_cluster)
        halvings = 0
        while new_fit[1] < fit[1] - 1.0e-12 && halvings < 30
            step ./= 2
            candidate = theta .+ step
            new_fit = _penalised(frailty, candidate, variance, sets, event_x, event_cluster)
            halvings += 1
        end
        theta .= candidate
        fit = new_fit
        maximum(abs, step) < 1.0e-10 && break
    end
    return (penalised = fit[1], loglik = fit[4], information = fit[3])
end

# The log likelihood with the frailties integrated out, at the penalised
# maximum for this variance. For a log-normal frailty it is the Laplace
# approximation.
function _marginal(frailty::LogNormalFrailty, theta, variance, sets, event_x, event_cluster)
    fit = _penalised_fit!(frailty, theta, variance, sets, event_x, event_cluster)
    clusters = fit.information[2:end, 2:end]
    return fit.penalised - logdet(Symmetric(variance .* clusters)) / 2, fit.information
end

# For a gamma frailty the integral is exact given the Breslow estimate of the
# baseline hazard, with the log frailties `b` at their EM estimates. Adding the
# number of events puts it on the scale of the partial likelihood: with a
# variance near zero it is the log partial likelihood without a frailty.
function _marginal(frailty::GammaFrailty, theta, variance, sets, event_x, event_cluster)
    fit = _penalised_fit!(frailty, theta, variance, sets, event_x, event_cluster)
    shape = 1 / variance
    b = view(theta, 2:length(theta))
    marginal = fit.loglik + sum(
        loggamma(shape + d) - loggamma(shape) + shape * log(shape) -
            (shape + d) * log(shape + d) + shape * bg + d
            for (d, bg) in zip(event_cluster, b)
    )
    return marginal, fit.information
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
function fit_frailty(f::Union{LogNormalFrailty, GammaFrailty}, strata, x, entry, time, event, cluster)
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
    objective(log_variance) =
        -first(_marginal(f, theta, exp(log_variance), sets, event_x, event_cluster))
    log_variance = _golden_section(objective, log.(f.variance_bounds)...)
    loglik, information = _marginal(f, theta, exp(log_variance), sets, event_x, event_cluster)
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
