"""
    permutation_test(rng, table, design, estimator; allocation,
                     cluster = :cluster, n_permutations = 999,
                     trial_kwargs...)

A permutation (randomisation) test of no effect for a cluster-randomised
design. The allocation of clusters, in the column `allocation` of `table`
(`:arm`, or `:intervention_time` for a stepped-wedge trial), is shuffled among
the clusters `n_permutations` times. Each time the analysis data are rebuilt
with [`trial_data`](@ref), with `trial_kwargs`, and analysed with
`estimator`. The p-value is the share of permutations, counting the observed
allocation, whose absolute [`z_statistic`](@ref) is at least the observed one,
up to a relative tolerance for rounding. Only clusters with an allocation in the
study (after applying `exclude`) are shuffled. The others, such as
`"not_enrolled"` clusters, keep theirs.
An allocation with every case in one arm has an infinite statistic. One where
the estimator gives no effect, as when neither arm has a case, has a statistic
of zero.
Unlike a model-based test, it keeps its type I error when risk changes over
time differently in different clusters, as [Bellan2015](@citet) found
for stepped-wedge trials.

Throws an `ArgumentError` if shuffling `allocation` cannot change the analysis
data, as when the analysis reads the arm from another column.

Returns a named tuple `(p_value, z)` with the observed z-statistic.
"""
function permutation_test(
        rng::AbstractRNG, table, design::AbstractDesign, estimator::AbstractEstimator;
        allocation::Symbol, cluster::Symbol = :cluster,
        n_permutations::Integer = 999, trial_kwargs...
    )
    n_permutations >= 1 || throw(ArgumentError("n_permutations must be at least 1"))
    columns = Tables.columntable(table)
    clusters = collect(Tables.getcolumn(columns, cluster))
    values = collect(Tables.getcolumn(columns, allocation))
    exclude = get(trial_kwargs, :exclude, nothing)
    excluded = exclude === nothing ? falses(length(clusters)) :
        collect(coalesce.(Tables.getcolumn(columns, exclude), false))
    by_cluster = Dict{eltype(clusters), eltype(values)}()
    for (c, v, out) in zip(clusters, values, excluded)
        out && continue
        isequal(get(by_cluster, c, v), v) ||
            throw(ArgumentError("$allocation must be the same for everyone in a cluster"))
        by_cluster[c] = v
    end
    filter!(p -> !ismissing(p.second) && string(p.second) != "not_enrolled", by_cluster)
    keys_ = collect(keys(by_cluster))
    function statistic(vs)
        estimate = estimate_effect(estimator, analysis_data(vs, design; cluster, trial_kwargs...))
        z = abs(z_statistic(estimate))
        return isnan(z) ? (isnan(estimate.effect) ? 0.0 : Inf) : z
    end
    observed = statistic(table)
    permuted = DataFrame(table)
    differing = findfirst(c -> !isequal(by_cluster[c], by_cluster[keys_[1]]), keys_)
    if differing !== nothing
        swapped = Dict(by_cluster)
        swapped[keys_[1]], swapped[keys_[differing]] = by_cluster[keys_[differing]], by_cluster[keys_[1]]
        permuted[!, allocation] = [get(swapped, c, v) for (c, v) in zip(clusters, values)]
        isequal(
            Tables.columntable(analysis_data(permuted, design; cluster, trial_kwargs...)),
            Tables.columntable(analysis_data(table, design; cluster, trial_kwargs...)),
        ) && throw(ArgumentError("shuffling $allocation does not change the analysis data, which does not read it"))
    end
    at_least = 1
    for _ in 1:n_permutations
        shuffled = Dict(zip(keys_, shuffle(rng, [by_cluster[c] for c in keys_])))
        permuted[!, allocation] = [get(shuffled, c, v) for (c, v) in zip(clusters, values)]
        z = statistic(permuted)
        at_least += z >= observed || isapprox(z, observed; rtol = 1.0e-8)
    end
    return (p_value = at_least / (n_permutations + 1), z = observed)
end
