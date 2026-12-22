using DataFrames, Statistics

function counts_data(stratum, cases_intervention, n_intervention, cases_control, n_control)
    arm = [fill("intervention", n_intervention); fill("control", n_control)]
    event = [1:n_intervention .<= cases_intervention; 1:n_control .<= cases_control]
    return DataFrame(arm = arm, event = event, time = 1.0, stratum = stratum)
end

struct IntervalOnly <: InterventionStudies.AbstractEstimator end
InterventionStudies.estimate_effect(::IntervalOnly, data; level = 0.95) = (effect = 0.5, lower = 0.0, upper = 0.8)

@testset "inverse-variance meta-analysis" begin
    data = vcat(counts_data(1, 10, 100, 25, 100), counts_data(2, 30, 200, 50, 150))
    pooled = estimate_effect(InverseVarianceMeta(AttackRateRatio(); strata = :stratum), data)
    log_ratios = [log((10 / 100) / (25 / 100)), log((30 / 200) / (50 / 150))]
    variances = [1 / 10 - 1 / 100 + 1 / 25 - 1 / 100, 1 / 30 - 1 / 200 + 1 / 50 - 1 / 150]
    weights = 1 ./ variances
    log_ratio = sum(weights .* log_ratios) / sum(weights)
    se = 1 / sqrt(sum(weights))
    @test pooled.effect ≈ 1 - exp(log_ratio)
    @test pooled.lower ≈ 1 - exp(log_ratio + 1.959963984540054 * se)
    @test pooled.upper ≈ 1 - exp(log_ratio - 1.959963984540054 * se)

    # A stratum without cases in an arm has no estimate and is left out.
    with_empty = vcat(data[data.stratum .== 1, :], counts_data(3, 0, 50, 4, 50))
    alone = estimate_effect(AttackRateRatio(), data[data.stratum .== 1, :])
    meta = estimate_effect(InverseVarianceMeta(AttackRateRatio(); strata = :stratum), with_empty)
    @test collect(meta) ≈ collect(alone)

    # A cluster-level stratum pools its Taylor standard error, which does not
    # depend on the t quantile of its own interval, and a stratum with one
    # cluster per arm is left out.
    function cluster_data(stratum, risks_intervention, risks_control; size = 20)
        rows = DataFrame[]
        for (arm, risks) in (("intervention", risks_intervention), ("control", risks_control))
            for (j, r) in enumerate(risks)
                cases = round(Int, r * size)
                push!(
                    rows, DataFrame(
                        arm = arm, cluster = string(stratum, arm, j), stratum = stratum, time = 1.0,
                        event = (1:size) .<= cases,
                    )
                )
            end
        end
        return reduce(vcat, rows)
    end
    small = cluster_data(1, [0.1, 0.3], [0.4, 0.6])
    large = cluster_data(2, [0.1, 0.15, 0.2, 0.25, 0.3], [0.3, 0.35, 0.4, 0.45, 0.5])
    taylor(r_v, r_c) = (
        log(mean(r_v)) - log(mean(r_c)),
        sqrt(var(r_v) / (length(r_v) * mean(r_v)^2) + var(r_c) / (length(r_c) * mean(r_c)^2)),
    )
    estimates = [taylor([0.1, 0.3], [0.4, 0.6]), taylor([0.1, 0.15, 0.2, 0.25, 0.3], [0.3, 0.35, 0.4, 0.45, 0.5])]
    w = [1 / se^2 for (_, se) in estimates]
    expected = sum(w .* first.(estimates)) / sum(w)
    clustered = InverseVarianceMeta(ClusterRiskRatio(); strata = :stratum)
    pooled = estimate_effect(clustered, vcat(small, large))
    @test pooled.effect ≈ 1 - exp(expected)
    @test pooled.lower ≈ 1 - exp(expected + 1.959963984540054 / sqrt(sum(w)))
    # Clusters with the same risk in each arm give a standard error of zero, as
    # exactly 0.0 or as rounding error, and are left out either way.
    for (r_v, r_c, size) in (([0.1, 0.1, 0.1], [0.4, 0.4, 0.4], 10), ([0.25, 0.25], [0.5, 0.5], 4))
        equal = cluster_data(4, r_v, r_c; size)
        @test InterventionStudies.log_ratio_se(ClusterRiskRatio(), equal)[2] < 1.0e-12
        @test collect(estimate_effect(clustered, vcat(small, large, equal))) ≈ collect(pooled)
    end
    single = cluster_data(3, [0.2], [0.5])
    @test collect(estimate_effect(clustered, vcat(small, large, single))) ≈ collect(pooled)

    # An estimator without a log ratio and standard error cannot be pooled.
    @test_throws ArgumentError estimate_effect(InverseVarianceMeta(IntervalOnly(); strata = :stratum), data)

    # A Cox stratum with no cases in an arm has no standard error and is left out.
    cox = InverseVarianceMeta(CoxHazardRatio(); strata = :stratum)
    strata = vcat(counts_data(1, 10, 100, 25, 100), counts_data(2, 30, 200, 50, 150), counts_data(3, 0, 40, 12, 40))
    @test !isfinite(InterventionStudies.log_ratio_se(CoxHazardRatio(), strata[strata.stratum .== 3, :])[2])
    @test collect(estimate_effect(cox, strata)) ≈ collect(estimate_effect(cox, strata[strata.stratum .!= 3, :]))

    # The design-effect estimator pools with its inflated standard error.
    design = InverseVarianceMeta(DesignEffectAttackRateRatio(); strata = :stratum)
    by_stratum = [InterventionStudies.log_ratio_se(DesignEffectAttackRateRatio(), d) for d in (small, large)]
    w = [1 / se^2 for (_, se) in by_stratum]
    @test estimate_effect(design, vcat(small, large)).effect ≈ 1 - exp(sum(w .* first.(by_stratum)) / sum(w))

    # A stratum with one cluster per arm has no design effect and is left out.
    @test isnan(InterventionStudies.log_ratio_se(DesignEffectAttackRateRatio(), single)[2])
    @test collect(estimate_effect(design, vcat(small, large, single))) ≈
        collect(estimate_effect(design, vcat(small, large)))

    # A meta-analysis can itself be pooled, over regions of strata.
    regions = copy(data)
    regions.region = fill("north", nrow(regions))
    inner = InverseVarianceMeta(AttackRateRatio(); strata = :stratum)
    nested = InverseVarianceMeta(inner; strata = :region)
    @test collect(estimate_effect(nested, regions)) ≈ collect(estimate_effect(inner, data))

    none = counts_data(1, 0, 50, 4, 50)
    @test all(isnan, estimate_effect(InverseVarianceMeta(CumulativeHazardRatio(); strata = :stratum), none))
end

@testset "score attack rate ratio cannot be pooled" begin
    data = vcat(counts_data(1, 5, 50, 10, 50), counts_data(2, 4, 50, 9, 50))
    @test_throws ArgumentError estimate_effect(InverseVarianceMeta(ScoreAttackRateRatio(); strata = :stratum), data)
end
