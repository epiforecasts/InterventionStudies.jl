using DataFrames

function counts_data(stratum, cases_intervention, n_intervention, cases_control, n_control)
    arm = [fill("intervention", n_intervention); fill("control", n_control)]
    event = [1:n_intervention .<= cases_intervention; 1:n_control .<= cases_control]
    return DataFrame(arm = arm, event = event, time = 1.0, stratum = stratum)
end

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

    none = counts_data(1, 0, 50, 4, 50)
    @test all(isnan, estimate_effect(InverseVarianceMeta(CumulativeHazardRatio(); strata = :stratum), none))
end
