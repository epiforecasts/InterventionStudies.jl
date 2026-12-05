"""
    intracluster_correlation(data)

The analysis of variance estimator of the intracluster correlation of a
binary outcome (Donner), from trial data with the columns `cluster` and
`event`, pooled over arms. Clusters may differ in size.
"""
function intracluster_correlation(data)
    columns = Tables.columntable(data)
    totals = Dict{Any, Tuple{Int, Int}}()
    for (c, e) in zip(columns.cluster, columns.event)
        n, y = get(totals, c, (0, 0))
        totals[c] = (n + 1, y + e)
    end
    sizes = [n for (n, _) in values(totals)]
    cases = [y for (_, y) in values(totals)]
    k, total = length(sizes), sum(sizes)
    k >= 2 || throw(ArgumentError("at least two clusters are needed"))
    p = sum(cases) / total
    between = sum(@. sizes * (cases / sizes - p)^2) / (k - 1)
    within = sum(@. cases * (1 - cases / sizes)) / (total - k)
    n0 = (total - sum(abs2, sizes) / total) / (k - 1)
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
