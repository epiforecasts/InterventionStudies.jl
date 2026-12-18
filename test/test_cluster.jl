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
        c = arm_counts(data; outcome = :event)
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

    # By hand, with the two-proportion formula.
    z = quantile(Normal(), 0.975) + quantile(Normal(), 0.8)
    people = z^2 * (0.2 * 0.8 + 0.1 * 0.9) / 0.1^2
    @test cluster_sample_size(0.2, 0.1; cluster_size = 10, icc = 0.0) == ceil(Int, people / 10)
    @test cluster_sample_size(0.2, 0.1; cluster_size = 10, icc = 0.1) == ceil(Int, people / 10 * 1.9)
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

    # The default for a unit calls assign without it.
    r = ClusterRandomised()
    @test InterventionStudies.assign(r, StableRNG(2), "x") == InterventionStudies.assign(r, StableRNG(2))
end
