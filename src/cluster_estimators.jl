"""
    ClusterRiskRatio()

Effect as one minus the ratio of the mean risk of a case per cluster, intervention
arm over control arm, the cluster-level analysis of a cluster-randomised trial
(Hayes and Moulton). Each cluster counts once, whatever its size, so outcomes
that are correlated within clusters do not narrow the interval. The interval
is a Taylor-series interval on the log scale, with a t quantile on the number
of clusters minus two degrees of freedom.

The trial data need a `cluster` column, as [`trial_data`](@ref) gives for a
[`ClusterRandomised`](@ref) design.
"""
struct ClusterRiskRatio <: AbstractEstimator end

function estimate_effect(::ClusterRiskRatio, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    columns = Tables.columntable(data)
    totals = Dict{Any, Tuple{String, Int, Int}}()
    for (a, c, e) in zip(columns.arm, columns.cluster, columns.event)
        arm, n, cases = get(totals, c, (string(a), 0, 0))
        arm == string(a) ||
            throw(ArgumentError("cluster $c has people in both arms"))
        totals[c] = (arm, n + 1, cases + e)
    end
    risks(label) = [cases / n for (arm, n, cases) in values(totals) if arm == label]
    intervention, control = risks("intervention"), risks("control")
    k_v, k_c = length(intervention), length(control)
    (k_v >= 2 && k_c >= 2) ||
        throw(ArgumentError("each arm needs at least two clusters"))
    m_v, m_c = mean(intervention), mean(control)
    log_ratio = log(m_v) - log(m_c)
    se = sqrt(var(intervention) / (k_v * m_v^2) + var(control) / (k_c * m_c^2))
    t = quantile(TDist(k_v + k_c - 2), (1 + level) / 2)
    defined = isfinite(log_ratio) && isfinite(se)
    return (
        effect = 1 - exp(log_ratio),
        lower = defined ? 1 - exp(log_ratio + t * se) : NaN,
        upper = defined ? 1 - exp(log_ratio - t * se) : NaN,
    )
end
