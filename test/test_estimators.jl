using DataFrames
using Distributions
using StableRNGs

@testset "estimate by hand" begin
    c = ArmCounts(20, 200, 50, 200)
    r = estimate_effect(AttackRateRatio(), c)
    @test r.effect ≈ 1 - 0.1 / 0.25
    se = sqrt(1 / 20 - 1 / 200 + 1 / 50 - 1 / 200)
    @test r.lower ≈ 1 - 0.4 * exp(1.959963984540054 * se)
    @test r.upper ≈ 1 - 0.4 * exp(-1.959963984540054 * se)

    h = estimate_effect(CumulativeHazardRatio(), c)
    @test h.effect ≈ 1 - log(0.9) / log(0.75)
    @test h.lower < h.effect < h.upper

    @test estimate_effect(AttackRateRatio(), c; level = 0.5).upper < r.upper
    @test_throws ArgumentError estimate_effect(AttackRateRatio(), c; level = 1.0)

    none = estimate_effect(AttackRateRatio(), ArmCounts(0, 100, 10, 100))
    @test none.effect == 1
    @test isnan(none.lower) && isnan(none.upper)
    all_cases = estimate_effect(CumulativeHazardRatio(), ArmCounts(5, 100, 100, 100))
    @test isnan(all_cases.lower) && isnan(all_cases.upper)
end

# Independent outcomes with known risks: each estimator's interval should
# cover the efficacy it targets at close to the nominal rate.
@testset "interval coverage, independent outcomes" begin
    rng = StableRNG(11)
    n, p_control, efficacy, reps = 500, 0.3, 0.6, 4000
    targets = (
        (AttackRateRatio(), (1 - efficacy) * p_control),
        (CumulativeHazardRatio(), 1 - (1 - p_control)^(1 - efficacy)),
    )
    for (estimator, p_treated) in targets
        covered = count(1:reps) do _
            c = ArmCounts(
                rand(rng, Binomial(n, p_treated)), n,
                rand(rng, Binomial(n, p_control)), n
            )
            r = estimate_effect(estimator, c)
            r.lower <= efficacy <= r.upper
        end
        @test 0.93 <= covered / reps <= 0.97
    end
end

@testset "IncidenceRateRatio by hand" begin
    data = DataFrame(
        arm = vcat(fill("intervention", 4), fill("control", 4)),
        time = [1.0, 2.0, 3.0, 4.0, 0.5, 1.0, 2.0, 4.0],
        event = [true, false, false, false, true, true, true, false],
    )
    r = estimate_effect(IncidenceRateRatio(), data)
    @test r.effect ≈ 1 - (1 / 10) / (3 / 7.5)
    se = sqrt(1 / 1 + 1 / 3)
    @test r.lower ≈ 1 - (1 / 10) / (3 / 7.5) * exp(1.959963984540054 * se)
    @test r.upper ≈ 1 - (1 / 10) / (3 / 7.5) * exp(-1.959963984540054 * se)

    # Rows entering the risk set later contribute person-time from entry.
    data.entry = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0]
    @test estimate_effect(IncidenceRateRatio(; entry = :entry), data).effect ≈
        1 - (1 / 7) / (3 / 5.5)
    data.entry[1] = 1.5
    @test_throws ArgumentError estimate_effect(IncidenceRateRatio(; entry = :entry), data)

    data.event[1] = false
    none = estimate_effect(IncidenceRateRatio(), data)
    @test none.effect == 1
    @test isnan(none.lower) && isnan(none.upper)
    @test InterventionStudies.log_ratio_se(IncidenceRateRatio(), data) == (-Inf, Inf)

    data.event[1] = true
    data.event[5:7] .= false
    no_control = estimate_effect(IncidenceRateRatio(), data)
    @test no_control.effect == -Inf
    @test isnan(no_control.lower) && isnan(no_control.upper)
    @test InterventionStudies.log_ratio_se(IncidenceRateRatio(), data) == (Inf, Inf)

    data.event[1] = false
    neither = estimate_effect(IncidenceRateRatio(), data)
    @test isnan(neither.effect) && isnan(neither.lower) && isnan(neither.upper)
end

@testset "IncidenceRateRatio interval coverage, constant hazards" begin
    rng = StableRNG(12)
    n, hazard, efficacy, follow_up, reps = 300, 0.2, 0.6, 3.0, 2000
    covered = count(1:reps) do _
        rates = vcat(fill(hazard * (1 - efficacy), n), fill(hazard, n))
        t = rand.(rng, Exponential.(1 ./ rates))
        data = DataFrame(
            arm = vcat(fill("intervention", n), fill("control", n)),
            time = min.(t, follow_up), event = t .<= follow_up,
        )
        r = estimate_effect(IncidenceRateRatio(), data)
        r.lower <= efficacy <= r.upper
    end
    @test 0.93 <= covered / reps <= 0.97
end

# Reference intervals from `riskscoreci` of the R package PropCIs 0.3-0, which
# searches in steps of 0.01%, so the bounds agree to about that.
@testset "ScoreAttackRateRatio against PropCIs" begin
    reference = [
        ((3, 50_000, 12, 50_000), 0.95, (0.075821811904, 0.824270811133)),
        ((0, 50_000, 5, 50_000), 0.95, (0.0, 0.768258334651)),
        ((7, 40, 3, 60), 0.9, (1.24770443701, 9.92412264216)),
        ((4, 50_000, 0, 50_000), 0.95, (1.04131189404, Inf)),
        ((10, 100, 20, 100), 0.95, (0.248523972405, 0.993229140214)),
        ((0, 50_000, 1, 50_000), 0.95, (0.0, 3.8413957188)),
        ((5, 5, 3, 10), 0.95, (1.40888824826, 9.27718936851)),
        ((3, 10, 5, 5), 0.95, (0.10778492399, 0.70977950255)),
        ((5, 5, 5, 5), 0.95, (0.565517535217, 1.768291764139)),
        ((0, 5, 5, 5), 0.95, (0.0, 0.434500248039)),
        ((5, 5, 0, 5), 0.95, (2.30158885814, Inf)),
        ((0, 20, 20, 20), 0.95, (0.0, 0.161135578365)),
        ((20, 20, 0, 20), 0.95, (6.20635543254, Inf)),
    ]
    for (counts, level, (lower_ratio, upper_ratio)) in reference
        x1, n1, x2, n2 = counts
        r = estimate_effect(ScoreAttackRateRatio(), ArmCounts(counts...); level)
        @test r.effect ≈ 1 - (x1 / n1) / (x2 / n2)
        @test isapprox(1 - r.upper, lower_ratio; rtol = 2.0e-4, atol = 1.0e-12)
        @test isapprox(1 - r.lower, upper_ratio; rtol = 2.0e-4)
    end
    # The estimate matches that of AttackRateRatio when an arm has no cases.
    for counts in ((0, 100, 3, 100), (3, 100, 0, 100), (0, 100, 0, 100), (0, 0, 3, 100))
        score = estimate_effect(ScoreAttackRateRatio(), ArmCounts(counts...))
        wald = estimate_effect(AttackRateRatio(), ArmCounts(counts...))
        @test isequal(score.effect, wald.effect)
    end
    no_intervention = estimate_effect(ScoreAttackRateRatio(), ArmCounts(0, 100, 3, 100))
    @test no_intervention.effect == 1 && no_intervention.upper == 1
    @test isfinite(no_intervention.lower)
    no_control = estimate_effect(ScoreAttackRateRatio(), ArmCounts(3, 100, 0, 100))
    @test no_control.effect == -Inf && no_control.lower == -Inf
    @test isfinite(no_control.upper)
    none = estimate_effect(ScoreAttackRateRatio(), ArmCounts(0, 100, 0, 100))
    @test isnan(none.effect) && isnan(none.lower) && isnan(none.upper)
    empty_arm = estimate_effect(ScoreAttackRateRatio(), ArmCounts(0, 0, 3, 100))
    @test isnan(empty_arm.effect) && isnan(empty_arm.lower) && isnan(empty_arm.upper)
    data = DataFrame(arm = ["intervention", "control", "control"], event = [false, true, true])
    @test estimate_effect(ScoreAttackRateRatio(), data) ==
        estimate_effect(ScoreAttackRateRatio(), ArmCounts(0, 1, 2, 2))
end

# With no cases in one arm the finite bound is the ratio at which the score
# statistic reaches the critical value, found here on a dense grid of log
# ratios and refined by bisection. Below a level of about 0.7, half a case in
# the empty arm already gives a ratio outside the interval.
@testset "ScoreAttackRateRatio with an arm without cases" begin
    function reference_bound(x1, n1, x2, n2, level)
        critical = quantile(Normal(), (1 + level) / 2)^2
        inside(θ) = InterventionStudies._koopman_chisq(θ, x1, n1, x2, n2) <= critical
        grid = exp.(range(log(1.0e-8), log(1.0e8); length = 40_001))
        # The interval reaches 0 when x1 == 0 and infinity when x2 == 0.
        k = x1 == 0 ? findlast(inside, grid) : findfirst(inside, grid)
        a, b = grid[k], x1 == 0 ? grid[k + 1] : grid[k - 1]
        for _ in 1:100
            m = sqrt(a * b)
            inside(m) ? (a = m) : (b = m)
        end
        return a
    end
    tables = (
        (0, 100, 3, 100), (3, 100, 0, 100), (0, 10, 1, 10),
        (1, 10, 0, 10), (0, 20, 20, 20), (20, 20, 0, 20),
    )
    for level in (0.2, 0.5, 0.95), counts in tables
        r = estimate_effect(ScoreAttackRateRatio(), ArmCounts(counts...); level)
        bound = reference_bound(counts..., level)
        if counts[1] == 0
            @test r.upper == 1
            @test isapprox(1 - r.lower, bound; rtol = 1.0e-8)
        else
            @test r.lower == -Inf
            @test isapprox(1 - r.upper, bound; rtol = 1.0e-8)
        end
    end
    # `riskscoreci` of the R package PropCIs 0.3-0 at level 0.5.
    propcis = [
        ((0, 100, 3, 100), (0.0, 0.151046731097)),
        ((0, 10, 1, 10), (0.0, 0.440842250837)),
        ((0, 20, 20, 20), (0.0, 0.0222411711064)),
        ((3, 100, 0, 100), (6.62046767098, Inf)),
        ((1, 10, 0, 10), (2.26838511531, Inf)),
        ((20, 20, 0, 20), (44.9621867664, Inf)),
    ]
    for (counts, (lower_ratio, upper_ratio)) in propcis
        r = estimate_effect(ScoreAttackRateRatio(), ArmCounts(counts...); level = 0.5)
        @test isapprox(1 - r.upper, lower_ratio; rtol = 2.0e-4)
        @test isapprox(1 - r.lower, upper_ratio; rtol = 2.0e-4)
    end
end

# The score interval covers the true ratio at close to the nominal rate, also
# when cases are few enough that an arm often has none.
@testset "ScoreAttackRateRatio coverage" begin
    rng = StableRNG(5)
    n, p_control, efficacy, reps = 5000, 0.001, 0.7, 4000
    covered = count(1:reps) do _
        c = ArmCounts(
            rand(rng, Binomial(n, (1 - efficacy) * p_control)), n,
            rand(rng, Binomial(n, p_control)), n
        )
        r = estimate_effect(ScoreAttackRateRatio(), c)
        isnan(r.effect) || r.lower <= efficacy <= r.upper
    end
    @test 0.93 < covered / reps < 0.985
end

@testset "arm labels other than intervention and control raise an error" begin
    time = [1.0, 2, 1, 2, 1.5, 2]
    event = [true, false, true, true, true, false]
    third = DataFrame(
        arm = ["intervention", "intervention", "other", "other", "control", "control"],
        time = time, event = event
    )
    typo = DataFrame(
        arm = ["Intervention", "Intervention", "control", "control"],
        time = [1.0, 2, 1.5, 2], event = [true, false, true, false]
    )
    clustered = DataFrame(
        arm = ["intervention", "intervention", "other", "other", "control", "control"],
        cluster = [1, 1, 2, 2, 3, 3], event = event
    )
    interval = DataFrame(
        arm = ["Intervention", "control"], lower = [0.0, 0.0], upper = [1.0, 2.0]
    )
    for est in (
            AttackRateRatio(), CumulativeHazardRatio(), ScoreAttackRateRatio(),
            IncidenceRateRatio(), CoxHazardRatio(),
        )
        @test_throws "\"other\"" estimate_effect(est, third)
        @test_throws "\"Intervention\"" estimate_effect(est, typo)
    end
    @test_throws "\"other\"" InterventionStudies.log_ratio_se(AttackRateRatio(), third)
    @test_throws "\"other\"" estimate_effect(ClusterRiskRatio(), clustered)
    @test_throws "\"other\"" InterventionStudies.log_ratio_se(DesignEffectAttackRateRatio(), clustered)
    @test_throws "\"other\"" cox_loglikelihood(third)
    @test_throws "\"Intervention\"" interval_cox_loglikelihood(interval)
end

struct FixedLogRatio <: AbstractEstimator
    log_ratio::Float64
    se::Float64
end
InterventionStudies.log_ratio_se(est::FixedLogRatio, data) = (est.log_ratio, est.se)

@testset "an estimator with only log_ratio_se has a default estimate_effect" begin
    r = estimate_effect(FixedLogRatio(log(0.4), 0.2), nothing; level = 0.9)
    z = quantile(Normal(), 0.95)
    @test r.effect ≈ 0.6
    @test r.lower ≈ 1 - 0.4 * exp(z * 0.2)
    @test r.upper ≈ 1 - 0.4 * exp(-z * 0.2)
    @test isnan(estimate_effect(FixedLogRatio(log(0.4), Inf), nothing).lower)
    @test_throws ArgumentError estimate_effect(FixedLogRatio(0.0, 1.0), nothing; level = 1)
end
