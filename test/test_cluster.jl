using DataFrames
using Distributions
using StableRNGs
using Statistics

@testset "ClusterRandomised" begin
    d = ClusterRandomised()
    @test d.cluster == :community && d.coverage == 1
    @test_throws ArgumentError ClusterRandomised(coverage = 0)
    @test_throws ArgumentError ClusterRandomised(allocation = 0)

    table = DataFrame(
        arm = ["intervention", "intervention", "control", "control"],
        cluster = [1, 1, 2, 2], eligible = [true, false, true, true],
        event_time = [2.0, NaN, 5.0, 20.0],
    )
    data = trial_data(table, d; end_of_follow_up = 10.0)
    @test data.cluster == [1, 1, 2, 2]
    @test data.eligible == [true, false, true, true]
    @test data.event == [true, false, true, false]
end

@testset "ClusterRiskRatio" begin
    data = DataFrame(
        arm = repeat(["intervention", "intervention", "control", "control"]; inner = 10),
        cluster = repeat(1:4; inner = 10),
        time = ones(40),
        event = vcat(trues(2), falses(8), trues(4), falses(6), trues(5), falses(5), trues(7), falses(3)),
    )
    r = estimate_effect(ClusterRiskRatio(), data)
    @test r.effect ≈ 1 - 0.3 / 0.6
    se = sqrt(var([0.2, 0.4]) / (2 * 0.3^2) + var([0.5, 0.7]) / (2 * 0.6^2))
    t = quantile(TDist(2), 0.975)
    @test r.lower ≈ 1 - 0.5 * exp(t * se)
    @test r.upper ≈ 1 - 0.5 * exp(-t * se)
    same = DataFrame(
        arm = repeat(["intervention", "control"]; inner = 30), cluster = repeat(1:6; inner = 10),
        event = [i <= n for n in (2, 2, 2, 4, 4, 4) for i in 1:10]
    )
    r = estimate_effect(ClusterRiskRatio(), same)
    @test r.effect ≈ 0.5
    @test isnan(r.lower) && isnan(r.upper)
    @test isnan(InterventionStudies.log_ratio_se(ClusterRiskRatio(), same)[2])
    r = estimate_effect(AttackRateRatio(), ArmCounts(10, 10, 10, 10))
    @test isnan(r.lower) && isnan(r.upper)
    @test isnan(InterventionStudies.log_ratio_se(AttackRateRatio(), ArmCounts(10, 10, 10, 10))[2])
    mixed = copy(data)
    mixed.arm[1] = "control"
    @test_throws ArgumentError estimate_effect(ClusterRiskRatio(), mixed)

    # Clusters whose risks vary (beta-binomial outcomes): the interval should
    # cover the true ratio of mean risks at close to the nominal rate, where a
    # Cox model with a model-based error would not.
    rng = StableRNG(8)
    efficacy, reps, k, m = 0.5, 1000, 12, 50
    covered = naive = 0
    for _ in 1:reps
        arms = repeat(["intervention", "control"]; inner = k)
        risk = [rand(rng, Beta(2, 6)) * (a == "intervention" ? 1 - efficacy : 1) for a in arms]
        cases = rand.(rng, Binomial.(m, risk))
        data = DataFrame(
            arm = repeat(arms; inner = m), cluster = repeat(1:(2k); inner = m),
            time = ones(2k * m),
            event = reduce(vcat, [vcat(trues(c), falses(m - c)) for c in cases]),
        )
        r = estimate_effect(ClusterRiskRatio(), data)
        covered += r.lower <= efficacy <= r.upper
        c = arm_counts(data)
        a = estimate_effect(AttackRateRatio(), c)
        naive += a.lower <= efficacy <= a.upper
    end
    @test 0.92 <= covered / reps <= 0.98
    @test naive / reps < 0.85
end

@testset "DesignEffectAttackRateRatio" begin
    # By hand: the interval of AttackRateRatio widened by the square root of
    # the design effect.
    data = DataFrame(
        arm = repeat(["intervention", "intervention", "control", "control"]; inner = 10),
        cluster = repeat(1:4; inner = 10),
        time = ones(40),
        event = vcat(trues(2), falses(8), trues(4), falses(6), trues(5), falses(5), trues(7), falses(3)),
    )
    r = estimate_effect(DesignEffectAttackRateRatio(), data)
    @test r.effect ≈ 1 - 0.3 / 0.6
    ρ = intracluster_correlation(data; by = :arm)
    se = sqrt(1 / 6 - 1 / 20 + 1 / 12 - 1 / 20) * sqrt(1 + 9 * max(ρ, 0))
    z = quantile(Normal(), 0.975)
    @test r.lower ≈ 1 - 0.5 * exp(z * se)
    @test r.upper ≈ 1 - 0.5 * exp(-z * se)

    # A negative correlation, below -1 / (m - 1) for m the sum of the squared
    # cluster sizes over the number of people, is truncated at zero, leaving
    # the binomial interval.
    sizes, cases = [10, 20, 10, 20], [1, 2, 2, 4]
    data = DataFrame(
        arm = vcat([fill(a, n) for (a, n) in zip(["intervention", "intervention", "control", "control"], sizes)]...),
        cluster = vcat([fill(c, n) for (c, n) in enumerate(sizes)]...),
        time = ones(sum(sizes)),
        event = reduce(vcat, [vcat(trues(c), falses(n - c)) for (c, n) in zip(cases, sizes)]),
    )
    @test intracluster_correlation(data; by = :arm) < -1 / (sum(abs2, sizes) / sum(sizes) - 1)
    r = estimate_effect(DesignEffectAttackRateRatio(), data)
    a = estimate_effect(AttackRateRatio(), data)
    @test r.lower ≈ a.lower
    @test r.upper ≈ a.upper

    # Clusters of one person: the design effect is 1.
    singletons = DataFrame(
        arm = repeat(["intervention", "control"]; inner = 200), cluster = 1:400,
        time = ones(400),
        event = vcat(trues(20), falses(180), trues(60), falses(140)),
    )
    r = estimate_effect(DesignEffectAttackRateRatio(), singletons)
    a = estimate_effect(AttackRateRatio(), singletons)
    @test r.lower ≈ a.lower
    @test r.upper ≈ a.upper

    # A cluster label used in both arms is refused rather than counted once.
    shared = DataFrame(
        arm = repeat(["intervention", "intervention", "control", "control"]; inner = 10),
        cluster = repeat([1, 2, 1, 2]; inner = 10),
        time = ones(40), event = falses(40),
    )
    @test_throws ArgumentError estimate_effect(DesignEffectAttackRateRatio(), shared)

    # Clusters whose risks vary (beta-binomial outcomes): the widened interval
    # covers the true ratio at close to the nominal rate, the binomial one does
    # not.
    rng = StableRNG(9)
    efficacy, reps, k, m = 0.5, 1000, 30, 50
    covered = naive = 0
    for _ in 1:reps
        arms = repeat(["intervention", "control"]; inner = k)
        risk = [rand(rng, Beta(2, 6)) * (a == "intervention" ? 1 - efficacy : 1) for a in arms]
        cases = rand.(rng, Binomial.(m, risk))
        data = DataFrame(
            arm = repeat(arms; inner = m), cluster = repeat(1:(2k); inner = m),
            time = ones(2k * m),
            event = reduce(vcat, [vcat(trues(c), falses(m - c)) for c in cases]),
        )
        r = estimate_effect(DesignEffectAttackRateRatio(), data)
        covered += r.lower <= efficacy <= r.upper
        a = estimate_effect(AttackRateRatio(), data)
        naive += a.lower <= efficacy <= a.upper
    end
    @test 0.92 <= covered / reps <= 0.98
    @test naive / reps < 0.85

    # Clusters of unequal size, with a coefficient of variation of about 1.
    covered = 0
    for _ in 1:reps
        arms = repeat(["intervention", "control"]; inner = k)
        sizes = [max(2, round(Int, rand(rng, LogNormal(log(50) - 0.35, sqrt(log(2)))))) for _ in arms]
        risk = [rand(rng, Beta(2, 6)) * (a == "intervention" ? 1 - efficacy : 1) for a in arms]
        cases = rand.(rng, Binomial.(sizes, risk))
        data = DataFrame(
            arm = reduce(vcat, [fill(a, n) for (a, n) in zip(arms, sizes)]),
            cluster = reduce(vcat, [fill(i, n) for (i, n) in enumerate(sizes)]),
            time = ones(sum(sizes)),
            event = reduce(vcat, [vcat(trues(c), falses(n - c)) for (c, n) in zip(cases, sizes)]),
        )
        r = estimate_effect(DesignEffectAttackRateRatio(), data)
        covered += r.lower <= efficacy <= r.upper
    end
    @test 0.92 <= covered / reps <= 0.98
end

@testset "intracluster correlation and sample size" begin
    # Beta-binomial clusters: the intracluster correlation is 1 / (a + b + 1).
    rng = StableRNG(17)
    a, b, k, m = 2.0, 8.0, 10_000, 30
    risks = rand(rng, Beta(a, b), k)
    cases = rand.(rng, Binomial.(m, risks))
    data = DataFrame(
        cluster = repeat(1:k; inner = m),
        event = reduce(vcat, [vcat(trues(c), falses(m - c)) for c in cases]),
    )
    @test intracluster_correlation(data) ≈ 1 / (a + b + 1) atol = 0.01
    # Two arms with different mean risks and the same correlation, 1 / 11:
    # pooled, the difference between the arms counts as clustering; adjusted
    # for arm, it does not.
    risks = [rand(rng, i <= k ÷ 2 ? Beta(1, 9) : Beta(4, 6)) for i in 1:k]
    cases = rand.(rng, Binomial.(m, risks))
    arms = DataFrame(
        cluster = repeat(1:k; inner = m),
        arm = repeat(["intervention", "control"]; inner = k ÷ 2 * m),
        event = reduce(vcat, [vcat(trues(c), falses(m - c)) for c in cases]),
    )
    @test intracluster_correlation(arms; by = :arm) ≈ 1 / 11 atol = 0.01
    @test intracluster_correlation(arms) > 1 / 11 + 0.05
    independent = DataFrame(cluster = repeat(1:k; inner = m), event = rand(rng, k * m) .< 0.2)
    @test intracluster_correlation(independent) ≈ 0 atol = 0.01

    @test_throws ArgumentError intracluster_correlation(
        DataFrame(cluster = 1:6, event = [true, false, true, false, false, true])
    )
    @test isnan(intracluster_correlation(DataFrame(cluster = [1, 1, 2, 2], event = falses(4))))
    @test isnan(intracluster_correlation(DataFrame(cluster = [1, 1, 2, 2], event = trues(4))))

    # By hand, with the two-proportion formula.
    z = quantile(Normal(), 0.975) + quantile(Normal(), 0.8)
    people = z^2 * (0.2 * 0.8 + 0.1 * 0.9) / 0.1^2
    @test cluster_sample_size(0.2, 0.1; cluster_size = 10, icc = 0.0) == ceil(Int, people / 10)
    @test cluster_sample_size(0.2, 0.1; cluster_size = 10, icc = 0.1) == ceil(Int, people / 10 * 1.9)
    @test_throws ArgumentError cluster_sample_size(0.2, 0.2; cluster_size = 10, icc = 0.0)

    # The power is the inverse of the sample size: at the unrounded size it
    # is the power the size was computed for.
    @test cluster_power(0.2, 0.1; clusters = people / 10, cluster_size = 10, icc = 0.0) ≈ 0.8
    @test cluster_power(0.2, 0.1; clusters = people / 10 * 1.9, cluster_size = 10, icc = 0.1) ≈ 0.8
    @test cluster_power(0.1, 0.2; clusters = people, cluster_size = 1, icc = 0.0) ≈ 0.8
    # By hand: 100 people in each arm, risks 0.3 and 0.15.
    z = 0.15 / sqrt((0.3 * 0.7 + 0.15 * 0.85) / 100) - quantile(Normal(), 0.975)
    @test cluster_power(0.3, 0.15; clusters = 100, cluster_size = 1, icc = 0.0) ≈ cdf(Normal(), z)
    @test cluster_power(0.3, 0.15; clusters = 100, cluster_size = 1, icc = 0.0, alpha = 0.1) >
        cluster_power(0.3, 0.15; clusters = 100, cluster_size = 1, icc = 0.0)
    @test_throws ArgumentError cluster_power(0.2, 0.1; clusters = 0, cluster_size = 1, icc = 0.0)
end

@testset "cluster sample size and power reject impossible inputs" begin
    ok = (cluster_size = 10, icc = 0.1)
    @test_throws ArgumentError cluster_sample_size(1.5, 0.2; ok...)
    @test_throws ArgumentError cluster_sample_size(0.3, -0.1; ok...)
    @test_throws ArgumentError cluster_sample_size(0.3, 0.2; cluster_size = 0.5, icc = 0.1)
    @test_throws ArgumentError cluster_sample_size(0.3, 0.2; cluster_size = 10, icc = 1.5)
    @test_throws ArgumentError cluster_sample_size(0.3, 0.2; cluster_size = 10, icc = -0.1)
    @test_throws ArgumentError cluster_sample_size(0.3, 0.2; ok..., alpha = 0.0)
    @test_throws ArgumentError cluster_sample_size(0.3, 0.2; ok..., alpha = 2)
    @test_throws ArgumentError cluster_sample_size(0.3, 0.2; ok..., power = 1.0)
    @test_throws ArgumentError cluster_sample_size(0.3, 0.2; ok..., power = NaN)
    @test_throws ArgumentError cluster_power(1.5, 0.2; clusters = 10, ok...)
    @test_throws ArgumentError cluster_power(0.3, 0.2; clusters = 10, cluster_size = 0, icc = 0.1)
    @test_throws ArgumentError cluster_power(0.3, 0.2; clusters = 10, cluster_size = 10, icc = 2)
    @test_throws ArgumentError cluster_power(0.3, 0.2; clusters = 10, ok..., alpha = 2)
    @test_throws ArgumentError cluster_power(0.0, 0.0; clusters = 10, ok...)
    @test_throws ArgumentError cluster_power(1.0, 1.0; clusters = 10, ok...)
    @test cluster_sample_size(0.3, 0.2; ok...) > 0
end

@testset "cluster power against CRTSize" begin
    # Clusters in each arm from `CRTSize::n4props(pe, pc, m, ICC, alpha, power)$n`
    # in R (CRTSize 1.2), unrounded. Only sizes of 30 or more, below which
    # n4props iterates on t quantiles. At that size the power is `power`.
    # (risk_control, risk_intervention, cluster_size, icc, alpha, power, clusters)
    reference = (
        (0.1, 0.05, 5, 0.01, 0.05, 0.8, 89.79118416),
        (0.3, 0.15, 5, 0.1, 0.05, 0.8, 32.96529488),
        (0.1, 0.05, 5, 0.1, 0.05, 0.8, 120.8727479),
        (0.1, 0.05, 20, 0.1, 0.05, 0.8, 62.59481588),
        (0.1, 0.05, 100, 0.1, 0.05, 0.8, 47.05403401),
        (0.3, 0.15, 5, 0.01, 0.01, 0.8, 36.4383807),
        (0.1, 0.05, 5, 0.01, 0.01, 0.8, 133.6073959),
        (0.1, 0.05, 20, 0.01, 0.01, 0.8, 38.21942335),
        (0.3, 0.15, 5, 0.1, 0.01, 0.8, 49.05166633),
        (0.1, 0.05, 5, 0.1, 0.01, 0.8, 179.8561099),
        (0.1, 0.05, 20, 0.1, 0.01, 0.8, 93.13977119),
        (0.1, 0.05, 100, 0.1, 0.01, 0.8, 70.0154142),
        (0.3, 0.15, 5, 0.01, 0.05, 0.9, 32.78315995),
        (0.1, 0.05, 5, 0.01, 0.05, 0.9, 120.2049198),
        (0.1, 0.05, 20, 0.01, 0.05, 0.9, 34.38554197),
        (0.3, 0.15, 5, 0.1, 0.05, 0.9, 44.13117686),
        (0.1, 0.05, 5, 0.1, 0.05, 0.9, 161.8143151),
        (0.1, 0.05, 20, 0.1, 0.05, 0.9, 83.79669891),
        (0.1, 0.05, 100, 0.1, 0.05, 0.9, 62.99200125),
        (0.3, 0.15, 5, 0.01, 0.01, 0.9, 46.42368797),
        (0.1, 0.05, 5, 0.01, 0.01, 0.9, 170.2201892),
        (0.1, 0.05, 20, 0.01, 0.01, 0.9, 48.69279451),
        (0.3, 0.15, 5, 0.1, 0.01, 0.9, 62.49342611),
        (0.1, 0.05, 5, 0.1, 0.01, 0.9, 229.1425624),
        (0.3, 0.15, 20, 0.1, 0.01, 0.9, 32.36266709),
        (0.1, 0.05, 20, 0.1, 0.01, 0.9, 118.6631127),
        (0.1, 0.05, 100, 0.1, 0.01, 0.9, 89.20192608),
    )
    for (pc, pe, m, icc, alpha, power, clusters) in reference
        @test cluster_power(pc, pe; clusters, cluster_size = m, icc, alpha) ≈ power rtol = 1.0e-8
        @test cluster_power(pe, pc; clusters, cluster_size = m, icc, alpha) ≈ power rtol = 1.0e-8
    end
end

@testset "cases needed" begin
    # Brute force with binomial probabilities summed term by term: the smallest
    # n at which rejecting for at most c cases in the intervention arm has
    # size at most alpha and power at least `power`.
    function by_hand(ve, ve0, a, alpha, power)
        share(v) = a * (1 - v) / (a * (1 - v) + 1 - a)
        p0, p1 = share(ve0), share(ve)
        tail(n, c, p) = sum(binomial(big(n), k) * big(p)^k * big(1 - p)^(n - k) for k in 0:c)
        for n in 1:1000
            c = -1
            while c + 1 <= n && tail(n, c + 1, p0) <= alpha
                c += 1
            end
            c >= 0 && tail(n, c, p1) >= power && return n
        end
    end
    for (ve, ve0, a, alpha, power) in (
            (0.7, 0.3, 0.5, 0.05, 0.9), (0.7, 0.3, 0.5, 0.025, 0.9),
            (0.6, 0.0, 0.5, 0.025, 0.9), (0.5, 0.2, 2 / 3, 0.025, 0.8),
        )
        @test cases_needed(ve; null_efficacy = ve0, allocation = a, alpha, power) ==
            by_hand(ve, ve0, a, alpha, power)
    end
    # From R: the smallest n at which the largest count with
    # `binom.test(x, n, p0, alternative = "less")$p.value <= alpha` has
    # `pbinom(x, n, p1) >= power`.
    # (efficacy, null_efficacy, allocation, alpha, power, cases)
    reference = (
        (0.5, 0, 1 / 2, 0.025, 0.8, 72),
        (0.5, 0, 1 / 2, 0.025, 0.9, 92),
        (0.5, 0, 1 / 2, 0.05, 0.8, 58),
        (0.5, 0, 1 / 2, 0.05, 0.9, 78),
        (0.5, 0, 2 / 3, 0.025, 0.8, 68),
        (0.5, 0, 2 / 3, 0.025, 0.9, 94),
        (0.5, 0, 2 / 3, 0.05, 0.8, 58),
        (0.5, 0, 2 / 3, 0.05, 0.9, 79),
        (0.5, 0.3, 1 / 2, 0.025, 0.8, 307),
        (0.5, 0.3, 1 / 2, 0.025, 0.9, 400),
        (0.5, 0.3, 1 / 2, 0.05, 0.8, 238),
        (0.5, 0.3, 1 / 2, 0.05, 0.9, 331),
        (0.5, 0.3, 2 / 3, 0.025, 0.8, 288),
        (0.5, 0.3, 2 / 3, 0.025, 0.9, 376),
        (0.5, 0.3, 2 / 3, 0.05, 0.8, 226),
        (0.5, 0.3, 2 / 3, 0.05, 0.9, 310),
        (0.7, 0, 1 / 2, 0.025, 0.8, 28),
        (0.7, 0, 1 / 2, 0.025, 0.9, 35),
        (0.7, 0, 1 / 2, 0.05, 0.8, 21),
        (0.7, 0, 1 / 2, 0.05, 0.9, 28),
        (0.7, 0, 2 / 3, 0.025, 0.8, 25),
        (0.7, 0, 2 / 3, 0.025, 0.9, 33),
        (0.7, 0, 2 / 3, 0.05, 0.8, 18),
        (0.7, 0, 2 / 3, 0.05, 0.9, 25),
        (0.7, 0.3, 1 / 2, 0.025, 0.8, 55),
        (0.7, 0.3, 1 / 2, 0.025, 0.9, 69),
        (0.7, 0.3, 1 / 2, 0.05, 0.8, 44),
        (0.7, 0.3, 1 / 2, 0.05, 0.9, 60),
        (0.7, 0.3, 2 / 3, 0.025, 0.8, 47),
        (0.7, 0.3, 2 / 3, 0.025, 0.9, 62),
        (0.7, 0.3, 2 / 3, 0.05, 0.8, 37),
        (0.7, 0.3, 2 / 3, 0.05, 0.9, 53),
        (0.9, 0, 1 / 2, 0.025, 0.8, 9),
        (0.9, 0, 1 / 2, 0.025, 0.9, 12),
        (0.9, 0, 1 / 2, 0.05, 0.8, 8),
        (0.9, 0, 1 / 2, 0.05, 0.9, 11),
        (0.9, 0, 2 / 3, 0.025, 0.8, 8),
        (0.9, 0, 2 / 3, 0.025, 0.9, 10),
        (0.9, 0, 2 / 3, 0.05, 0.8, 5),
        (0.9, 0, 2 / 3, 0.05, 0.9, 7),
        (0.9, 0.3, 1 / 2, 0.025, 0.8, 15),
        (0.9, 0.3, 1 / 2, 0.025, 0.9, 19),
        (0.9, 0.3, 1 / 2, 0.05, 0.8, 13),
        (0.9, 0.3, 1 / 2, 0.05, 0.9, 17),
        (0.9, 0.3, 2 / 3, 0.025, 0.8, 12),
        (0.9, 0.3, 2 / 3, 0.025, 0.9, 14),
        (0.9, 0.3, 2 / 3, 0.05, 0.8, 9),
        (0.9, 0.3, 2 / 3, 0.05, 0.9, 11),
    )
    for (ve, ve0, a, alpha, power, n) in reference
        @test cases_needed(ve; null_efficacy = ve0, allocation = a, alpha, power) == n
    end
    @test_throws ArgumentError cases_needed(0.3; null_efficacy = 0.3)
    @test_throws ArgumentError cases_needed(1.0)
end

@testset "AllocatedClusters" begin
    allocation = Dict(
        "a" => (arm = :intervention, intervention_time = 0.0),
        "b" => (arm = :control, intervention_time = Inf),
    )
    d = AllocatedClusters(; cluster = :village, allocation)
    @test InterventionStudies.allocation_unit(d) == Clusters(:village)
    rng = StableRNG(1)
    @test InterventionStudies.assign(d, rng, "a") == allocation["a"]
    @test InterventionStudies.assign(d, rng, "b") == allocation["b"]
    @test_throws ArgumentError InterventionStudies.assign(d, rng, "c")
    @test_throws ArgumentError InterventionStudies.assign(d, rng)
    @test_throws ArgumentError AllocatedClusters(; allocation, coverage = 0)
    @test_throws ArgumentError AllocatedClusters(; allocation = Dict("a" => :intervention))

    table = DataFrame(
        arm = ["intervention", "control"], cluster = ["a", "b"], eligible = [true, true],
        event_time = [2.0, NaN],
    )
    @test trial_data(table, d; end_of_follow_up = 10.0) ==
        trial_data(table, ClusterRandomised(; cluster = :village); end_of_follow_up = 10.0)

    shifted = Dict(
        "a" => (arm = :intervention, intervention_time = 30.0),
        "b" => (arm = :control, intervention_time = 60.0),
    )
    table = DataFrame(
        arm = ["intervention", "intervention", "control", "control"], cluster = ["a", "a", "b", "b"],
        eligible = true, event_time = [10.0, 40.0, 10.0, 80.0],
    )
    data = trial_data(table, AllocatedClusters(; cluster = :village, allocation = shifted); end_of_follow_up = 100.0)
    @test data.arm == ["intervention", "control"]
    @test data.time == [10.0, 30.0]
    @test data.event == [true, false]
    @test data.cluster == ["a", "b"]

    same = Dict(
        "a" => (arm = :intervention, intervention_time = 30.0),
        "b" => (arm = :intervention, intervention_time = 30.0),
        "c" => (arm = :control, intervention_time = 60.0),
    )
    @test trial_data(
        table, AllocatedClusters(; allocation = same); end_of_follow_up = 100.0
    ).time == [10.0, 30.0]
    differing = Dict(
        "a" => (arm = :intervention, intervention_time = 30.0),
        "b" => (arm = :intervention, intervention_time = 40.0),
        "c" => (arm = :control, intervention_time = 60.0),
    )
    @test_throws ArgumentError trial_data(
        table, AllocatedClusters(; allocation = differing); end_of_follow_up = 100.0
    )
    differing_control = Dict(
        "a" => (arm = :intervention, intervention_time = 30.0),
        "b" => (arm = :control, intervention_time = 60.0),
        "c" => (arm = :control, intervention_time = Inf),
    )
    @test_throws ArgumentError trial_data(
        table, AllocatedClusters(; allocation = differing_control); end_of_follow_up = 100.0
    )

    r = ClusterRandomised()
    @test InterventionStudies.assign(r, StableRNG(2), "x") == InterventionStudies.assign(r, StableRNG(2))
end

@testset "intracluster_correlation with unequal clusters" begin
    cluster_data(sizes, cases, arms) = DataFrame(
        arm = reduce(vcat, [fill(a, n) for (a, n) in zip(arms, sizes)]),
        cluster = reduce(vcat, [fill(c, n) for (c, n) in enumerate(sizes)]),
        event = reduce(vcat, [vcat(trues(y), falses(n - y)) for (y, n) in zip(cases, sizes)]),
    )

    sizes, cases = [5, 20, 8, 40, 12, 3], [1, 9, 2, 20, 3, 2]
    N, k, p = sum(sizes), length(sizes), sum(cases) / sum(sizes)
    msb = sum(sizes .* (cases ./ sizes .- p) .^ 2) / (k - 1)
    msw = sum(cases .* (1 .- cases ./ sizes)) / (N - k)
    n0 = (N - sum(abs2, sizes) / N) / (k - 1)
    ρ = (msb - msw) / (msb + (n0 - 1) * msw)
    @test ρ ≈ 0.003037 atol = 1.0e-7
    data = cluster_data(sizes, cases, fill("a", k))
    @test intracluster_correlation(data) ≈ ρ
    mean_size = (msb - msw) / (msb + (N / k - 1) * msw)
    @test mean_size ≈ 0.0025904 atol = 1.0e-7
    @test !isapprox(intracluster_correlation(data), mean_size; atol = 1.0e-4)

    sizes = [6, 14, 10, 25, 8, 12, 30, 5, 15]
    cases = [1, 3, 2, 6, 2, 4, 9, 1, 5]
    arms = [fill("intervention", 4); fill("control", 5)]
    data = cluster_data(sizes, cases, arms)
    N, k = sum(sizes), length(sizes)
    groups = unique(arms)
    between = squares = 0.0
    for g in groups
        i = arms .== g
        p_g = sum(cases[i]) / sum(sizes[i])
        between += sum(sizes[i] .* (cases[i] ./ sizes[i] .- p_g) .^ 2)
        squares += sum(abs2, sizes[i]) / sum(sizes[i])
    end
    df = k - length(groups)
    msb = between / df
    msw = sum(cases .* (1 .- cases ./ sizes)) / (N - k)
    n0 = (N - squares) / df
    ρ = (msb - msw) / (msb + (n0 - 1) * msw)
    @test intracluster_correlation(data; by = :arm) ≈ ρ
    @test !isapprox(intracluster_correlation(data), ρ; atol = 1.0e-3)
    wrong = (msb - msw) / (msb + ((N - sum(abs2, sizes) / N) / df - 1) * msw)
    @test !isapprox(wrong, ρ; atol = 1.0e-4)
end

@testset "An allocation other than one half sets the share in the intervention arm" begin
    for design in (
            IndividuallyRandomised(allocation = 0.2),
            ClusterRandomised(allocation = 0.2),
            RingTrial(allocation = 0.2),
        )
        rng = StableRNG(1)
        share = mean(InterventionStudies.assign(design, rng).arm === :intervention for _ in 1:100_000)
        @test share ≈ 0.2 atol = 0.005
    end
end
