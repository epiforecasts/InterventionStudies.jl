"""
    ClusterRiskRatio()

Effect as one minus the ratio of the mean risk of a case per cluster, intervention
arm over control arm, the cluster-level analysis of a cluster-randomised trial
(Hayes and Moulton). Each cluster counts once, whatever its size, so outcomes
that are correlated within clusters do not narrow the interval. The interval
is a Taylor-series interval on the log scale, with a t quantile on the number
of clusters minus two degrees of freedom.

The trial data need a `cluster` column, as [`trial_data`](@ref) gives for a
[`ClusterRandomised`](@ref) design, with no missing cluster.
"""
struct ClusterRiskRatio <: AbstractEstimator end

function estimate_effect(::ClusterRiskRatio, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    intervention, control = _cluster_risks(data)
    k_v, k_c = length(intervention), length(control)
    (k_v >= 2 && k_c >= 2) ||
        throw(ArgumentError("each arm needs at least two clusters"))
    log_ratio, se = _cluster_log_ratio_se(intervention, control)
    t = quantile(TDist(k_v + k_c - 2), (1 + level) / 2)
    defined = isfinite(log_ratio) && isfinite(se)
    return (
        effect = 1 - exp(log_ratio),
        lower = defined ? 1 - exp(log_ratio + t * se) : NaN,
        upper = defined ? 1 - exp(log_ratio - t * se) : NaN,
    )
end

# The Taylor-series standard error, for pooling with other strata. A stratum
# with fewer than two clusters in an arm has no estimate of the variance
# between clusters.
function log_ratio_se(::ClusterRiskRatio, data)
    intervention, control = _cluster_risks(data)
    (length(intervention) >= 2 && length(control) >= 2) || return (NaN, NaN)
    return _cluster_log_ratio_se(intervention, control)
end

# The risk of a case in each cluster of each arm.
function _cluster_risks(data)
    columns = Tables.columntable(data)
    totals = Dict{Any, Tuple{String, Int, Int}}()
    _intervention_rows(columns.arm)
    for (a, c, e) in zip(columns.arm, columns.cluster, columns.event)
        ismissing(c) && throw(ArgumentError("column cluster has a missing cluster"))
        arm, n, cases = get(totals, c, (string(a), 0, 0))
        arm == string(a) ||
            throw(ArgumentError("cluster $c has people in both arms"))
        totals[c] = (arm, n + 1, cases + e)
    end
    risks(label) = [cases / n for (arm, n, cases) in values(totals) if arm == label]
    return risks("intervention"), risks("control")
end

function _cluster_log_ratio_se(intervention, control)
    m_v, m_c = mean(intervention), mean(control)
    log_ratio = log(m_v) - log(m_c)
    se = sqrt(
        var(intervention) / (length(intervention) * m_v^2) +
            var(control) / (length(control) * m_c^2)
    )
    return (log_ratio, se)
end

"""
    DesignEffectAttackRateRatio()

Effect as one minus the ratio of attack rates, intervention over control, as
[`AttackRateRatio`](@ref), with the variance of the log ratio multiplied by the
design effect `1 + (m - 1) ρ` to allow for clustering. `m` is the mean size
of the cluster of a person, the sum of the squared cluster sizes over the number
of people, which is the cluster size when all clusters are the same size, and `ρ` the [`intracluster_correlation`](@ref) of the same data, adjusted
for arm and truncated at zero, so the interval is never narrower than that of
`AttackRateRatio`. The interval has the form of that in the published code of
[Hitchings2017](@citet) for ring trials, but their code estimates
`ρ` around the risk pooled over both arms, which gives a wider interval when the
intervention works. Unlike [`ClusterRiskRatio`](@ref) it weights every person
equally.

The trial data need a `cluster` column, as [`trial_data`](@ref) gives for a
[`ClusterRandomised`](@ref) or [`RingTrial`](@ref) design. With one cluster in
each arm the correlation cannot be estimated, and the interval is `NaN`.
"""
struct DesignEffectAttackRateRatio <: AbstractEstimator end

estimate_effect(est::DesignEffectAttackRateRatio, data; level::Real = 0.95) =
    _effect_interval(log_ratio_se(est, data)..., level)

function log_ratio_se(::DesignEffectAttackRateRatio, data)
    columns = Tables.columntable(data)
    arm_of, sizes = Dict{Any, Any}(), Dict{Any, Int}()
    for (a, c) in zip(columns.arm, columns.cluster)
        get!(arm_of, c, a) == a ||
            throw(ArgumentError("cluster $c has people in both arms"))
        sizes[c] = get(sizes, c, 0) + 1
    end
    # The size of the cluster of a person picked at random, which sets the
    # inflation of the variance of an attack rate when cluster sizes vary.
    m = sum(abs2, values(sizes)) / length(columns.cluster)
    log_ratio, se = log_ratio_se(AttackRateRatio(), _data_counts(data))
    # With one cluster per arm there is no estimate of the correlation.
    m == 1 || length(sizes) > length(unique(values(arm_of))) || return (log_ratio, NaN)
    # Clusters of one person leave the correlation undefined but cannot
    # inflate the variance.
    design_effect = m == 1 ? 1.0 :
        1 + (m - 1) * max(intracluster_correlation(data; by = :arm), 0.0)
    return (log_ratio, se * sqrt(design_effect))
end
