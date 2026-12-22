"""
    intracluster_correlation(data; by = nothing)

The analysis of variance estimator of the intracluster correlation of a
binary outcome (Donner), from trial data with the columns `cluster` and
`event`. Clusters may differ in size. Without `by` the estimate pools all
clusters. With `by` naming a column, such as `:arm`, each group of clusters in
that column has its own mean risk: the estimate then uses the variation of
clusters around the mean of their group, adjusting for that covariate as
Shoukri et al. do.

Throws an `ArgumentError` with fewer than two clusters in a group or when every
cluster has one person. The estimate is `NaN` when every person or no person
is a case.
"""
function intracluster_correlation(data; by::Union{Nothing, Symbol} = nothing)
    columns = Tables.columntable(data)
    groups = by === nothing ? Iterators.repeated(nothing) : Tables.getcolumn(columns, by)
    totals = Dict{Any, Tuple{Int, Int}}()
    for (g, c, e) in zip(groups, columns.cluster, columns.event)
        n, y = get(totals, (g, c), (0, 0))
        totals[(g, c)] = (n + 1, y + e)
    end
    group_totals = Dict{Any, Tuple{Int, Int}}()
    for ((g, _), (n, y)) in totals
        n_g, y_g = get(group_totals, g, (0, 0))
        group_totals[g] = (n_g + n, y_g + y)
    end
    k, total = length(totals), sum(first, values(group_totals))
    df = k - length(group_totals)
    df >= 1 || throw(ArgumentError("at least two clusters are needed in a group"))
    total > k || throw(ArgumentError("clusters of one person leave the correlation undefined"))
    between = within = squares = 0.0
    for ((g, _), (n, y)) in totals
        n_g, y_g = group_totals[g]
        between += n * (y / n - y_g / n_g)^2
        within += y * (1 - y / n)
        squares += n^2 / n_g
    end
    between /= df
    within /= total - k
    n0 = (total - squares) / df
    return (between - within) / (between + (n0 - 1) * within)
end

"""
    cluster_sample_size(risk_control, risk_intervention; cluster_size, icc,
                        alpha = 0.05, power = 0.8)

Clusters needed in each arm to detect a difference between the risks of a case
in the two arms, `risk_control` and `risk_intervention`, with a two-sided test at
level `alpha`: the sample size for comparing two proportions, divided by the
cluster size and multiplied by the design effect `1 + icc (cluster_size - 1)`.
This is the calculation of Hitchings, Grais and Lipsitch (2017) for ring
trials. Rounded up to a whole number of clusters.
"""
function cluster_sample_size(
        risk_control::Real, risk_intervention::Real; cluster_size::Real, icc::Real,
        alpha::Real = 0.05, power::Real = 0.8
    )
    _check_cluster_inputs(risk_control, risk_intervention, cluster_size, icc, alpha)
    0 < power < 1 || throw(ArgumentError("power must be between 0 and 1"))
    z = quantile(Normal(), 1 - alpha / 2) + quantile(Normal(), power)
    variance = risk_control * (1 - risk_control) + risk_intervention * (1 - risk_intervention)
    individuals = z^2 * variance / (risk_control - risk_intervention)^2
    return ceil(Int, individuals / cluster_size * (1 + icc * (cluster_size - 1)))
end

function _check_cluster_inputs(risk_control, risk_intervention, cluster_size, icc, alpha)
    0 <= risk_control <= 1 && 0 <= risk_intervention <= 1 ||
        throw(ArgumentError("the risks must be between 0 and 1"))
    risk_control != risk_intervention ||
        throw(ArgumentError("the risks must differ"))
    cluster_size >= 1 || throw(ArgumentError("cluster_size must be at least 1"))
    0 <= icc <= 1 || throw(ArgumentError("icc must be between 0 and 1"))
    0 < alpha < 1 || throw(ArgumentError("alpha must be between 0 and 1"))
    return nothing
end

"""
    cluster_power(risk_control, risk_intervention; clusters, cluster_size, icc,
                  alpha = 0.05)

The power of a two-sided test at level `alpha` to detect a difference between
the risks of a case in the two arms, `risk_control` and `risk_intervention`,
with `clusters` clusters in each arm: the inverse of
[`cluster_sample_size`](@ref), from the same normal approximation for comparing
two proportions with the variance inflated by the design effect
`1 + icc (cluster_size - 1)`. With `cluster_size = 1` and `icc = 0` it is the
power of an individually randomised trial with `clusters` people in each arm.
The power to reject in the opposite direction is left out, as in the sample
size formula.
"""
function cluster_power(
        risk_control::Real, risk_intervention::Real; clusters::Real, cluster_size::Real,
        icc::Real, alpha::Real = 0.05
    )
    _check_cluster_inputs(risk_control, risk_intervention, cluster_size, icc, alpha)
    clusters > 0 || throw(ArgumentError("clusters must be positive"))
    variance = risk_control * (1 - risk_control) + risk_intervention * (1 - risk_intervention)
    people = clusters * cluster_size / (1 + icc * (cluster_size - 1))
    z = abs(risk_control - risk_intervention) * sqrt(people / variance)
    return cdf(Normal(), z - quantile(Normal(), 1 - alpha / 2))
end

"""
    cases_needed(efficacy; null_efficacy = 0.0, allocation = 0.5,
                 alpha = 0.025, power = 0.9)

The number of cases a trial needs for an exact one-sided test at level `alpha`
to reject an efficacy of `null_efficacy` or less with probability `power`,
when the efficacy is `efficacy`. Given the total cases `n`, the cases in the
intervention arm are binomial with probability
`a (1 - VE) / (a (1 - VE) + 1 - a)` for efficacy `VE` and a share `allocation`
of participants `a` in the intervention arm. The test rejects when the cases
in the intervention arm are at most the largest number whose probability under
`null_efficacy` is at most `alpha`. This conditional test is the usual one for
event-driven vaccine trials.

The exact power does not rise steadily with `n`, because the binomial is
discrete. The result is the smallest `n` with at least `power`, and a few more
cases can have less.
"""
function cases_needed(
        efficacy::Real; null_efficacy::Real = 0.0, allocation::Real = 0.5,
        alpha::Real = 0.025, power::Real = 0.9
    )
    efficacy > null_efficacy ||
        throw(ArgumentError("efficacy must be above null_efficacy"))
    efficacy < 1 || throw(ArgumentError("efficacy must be below 1"))
    0 < allocation < 1 ||
        throw(ArgumentError("allocation must be between 0 and 1"))
    0 < alpha < 1 && 0 < power < 1 ||
        throw(ArgumentError("alpha and power must be between 0 and 1"))
    share(ve) = allocation * (1 - ve) / (allocation * (1 - ve) + 1 - allocation)
    null, alternative = share(null_efficacy), share(efficacy)
    function enough(n)
        critical = _critical_cases(n, null, alpha)
        return critical >= 0 && cdf(Binomial(n, alternative), critical) >= power
    end
    n = 1
    while !enough(n)
        n += 1
    end
    return n
end

# The largest number of cases in the intervention arm at which the test
# rejects, -1 if it cannot reject with `n` cases.
function _critical_cases(n, null, alpha)
    c = quantile(Binomial(n, null), alpha)
    while c >= 0 && cdf(Binomial(n, null), c) > alpha
        c -= 1
    end
    return c
end
