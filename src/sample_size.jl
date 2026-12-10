"""
    intracluster_correlation(data; by = nothing)

The analysis of variance estimator of the intracluster correlation of a
binary outcome (Donner), from trial data with the columns `cluster` and
`event`. Clusters may differ in size. Without `by` the estimate pools all
clusters. With `by` naming a column, such as `:arm`, each group of clusters in
that column has its own mean risk: the estimate then uses the variation of
clusters around the mean of their group, adjusting for that covariate as
Shoukri et al. do.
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
    risk_control != risk_intervention ||
        throw(ArgumentError("the risks must differ"))
    z = quantile(Normal(), 1 - alpha / 2) + quantile(Normal(), power)
    variance = risk_control * (1 - risk_control) + risk_intervention * (1 - risk_intervention)
    individuals = z^2 * variance / (risk_control - risk_intervention)^2
    return ceil(Int, individuals / cluster_size * (1 + icc * (cluster_size - 1)))
end
