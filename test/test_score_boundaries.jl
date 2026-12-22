using DataFrames
using Distributions
using StableRNGs

# A boundary written as one outside the package would be: a two-sided test at
# the same critical value at each look.
struct TwoSidedRepeatedTest <: AbstractScoreBoundary
    critical::Float64
end
function InterventionStudies.score_bounds(test::TwoSidedRepeatedTest, v)
    return (-test.critical * sqrt(v), test.critical * sqrt(v))
end

# The share of simulated trials stopping at each look with each conclusion,
# with the score statistic a Brownian motion with drift `effect`.
function simulated_stopping(rng, boundary, v, effect, reps)
    lower, upper = zeros(length(v)), zeros(length(v))
    z = zeros(length(v))
    for _ in 1:reps
        s, previous = 0.0, 0.0
        for k in eachindex(v)
            s += effect * (v[k] - previous) + sqrt(v[k] - previous) * randn(rng)
            previous = v[k]
            z[k] = s
        end
        result = monitor(boundary, z, v)
        result.conclusion === :lower && (lower[result.look] += 1)
        result.conclusion === :upper && (upper[result.look] += 1)
    end
    return lower ./ reps, upper ./ reps
end

stopped(distribution, conclusion) =
    distribution.probability[distribution.conclusion .== conclusion]

@testset "score statistics" begin
    # Equal arms: half the difference in cases, positive when the intervention
    # arm has fewer.
    counts = ArmCounts(12, 50, 30, 50)
    z, v = score_statistics(counts)
    @test z == 9
    @test v ≈ 50 * 50 * 42 * 58 / 100^3
    # Pearson's chi-squared statistic of the 2 x 2 table, from observed and
    # expected counts.
    counts = ArmCounts(7, 40, 19, 55)
    z, v = score_statistics(counts)
    observed = [7 33; 19 36]
    expected = sum(observed; dims = 2) * sum(observed; dims = 1) / sum(observed)
    @test z^2 / v ≈ sum((observed .- expected) .^ 2 ./ expected)
    @test z > 0
    @test_throws ArgumentError score_statistics(ArmCounts(0, 0, 0, 0))
end

@testset "repeated tests on the score scale" begin
    # One look: the power of a one-sided z-test.
    v, effect = 30.0, 0.5
    one_look = stopping_distribution(OneSidedRepeatedTest(0.025), [v]; log_odds_ratio = effect)
    @test only(stopped(one_look, :upper)) ≈
        ccdf(Normal(), quantile(Normal(), 0.975) - effect * sqrt(v))
    @test sum(one_look.probability) ≈ 1

    # Two-sided tests at the 5% level at 20 looks, against the integration
    # behind `crossing_probability`.
    t = collect(1:20) ./ 20
    critical = quantile(Normal(), 0.975)
    two_sided = stopping_distribution(TwoSidedRepeatedTest(critical), t)
    @test 1 - only(stopped(two_sided, :continue)) ≈
        crossing_probability(fill(critical, 20), t) atol = 1.0e-6
    @test sum(stopped(two_sided, :lower)) ≈ sum(stopped(two_sided, :upper))

    # One-sided tests at the 5% level at 20 looks. Brittain and Proschan (2016)
    # give 0.25 for this, which is the value of the two-sided tests above.
    one_sided = stopping_distribution(OneSidedRepeatedTest(0.05), t)
    _, simulated = simulated_stopping(StableRNG(3), OneSidedRepeatedTest(0.05), t, 0.0, 200_000)
    @test stopped(one_sided, :upper) ≈ simulated atol = 2.0e-3
    @test sum(stopped(one_sided, :upper)) ≈ 0.2145 atol = 1.0e-3
    @test sum(stopped(one_sided, :lower)) == 0
    @test sum(one_sided.probability) ≈ 1

    @test_throws ArgumentError OneSidedRepeatedTest(1.2)
    @test_throws MethodError stopping_distribution(OneSidedRepeatedTest(0.05), [1.0]; effect = 0.5)
    @test_throws ArgumentError stopping_distribution(OneSidedRepeatedTest(0.05), [2.0, 1.0])
    @test_throws ArgumentError stopping_distribution(OneSidedRepeatedTest(0.05), [1.0]; grid = 200)
end

@testset "triangular test" begin
    # The test of Cooper et al. (2015): 20 looks, one every 25 outcomes, with
    # half the outcomes in each arm.
    test = TriangularTest(6.399, 0.2105)
    @test InterventionStudies.score_bounds(test, 10.0) == (-6.399 + 0.6315 * 10, 6.399 + 2.105)
    looks(p) = 25 .* (1:20) .* p .* (1 - p) ./ 4

    # Designed to recommend an intervention without benefit with probability
    # 0.025, and one that doubles the odds of survival with probability 0.9.
    none = stopping_distribution(test, looks(0.5))
    @test sum(stopped(none, :upper)) ≈ 0.025 atol = 1.0e-3
    doubled = stopping_distribution(test, looks((0.5 + 2 / 3) / 2); log_odds_ratio = log(2))
    @test sum(stopped(doubled, :upper)) ≈ 0.9 atol = 2.0e-3
    @test sum(none.probability) ≈ 1
    @test sum(doubled.probability) ≈ 1

    # Against simulated trials, look by look.
    for (v, effect) in ((looks(0.5), 0.0), (looks(0.58), log(2)), (looks(0.58), -0.3))
        expected = stopping_distribution(test, v; log_odds_ratio = effect)
        lower, upper = simulated_stopping(StableRNG(5), test, v, effect, 200_000)
        @test stopped(expected, :lower) ≈ lower atol = 3.0e-3
        @test stopped(expected, :upper) ≈ upper atol = 3.0e-3
    end

    # Past the point where the lines meet the test always stops, with the
    # lower conclusion wherever both lines are reached.
    v = 40.0
    lower, upper = InterventionStudies.score_bounds(test, v)
    @test lower > upper
    @test monitor(test, [(lower + upper) / 2], [v]) == (look = 1, conclusion = :lower)
    @test monitor(test, [lower + 1], [v]) == (look = 1, conclusion = :upper)
    closed = stopping_distribution(test, [v])
    @test only(stopped(closed, :upper)) ≈ ccdf(Normal(0, sqrt(v)), lower)
    @test only(stopped(closed, :lower)) ≈ cdf(Normal(0, sqrt(v)), lower)
    @test only(stopped(closed, :continue)) == 0

    @test monitor(test, [0.0, 1.0], [1.0, 2.0]) == (look = 2, conclusion = :continue)
    @test monitor(test, [0.0, 9.0, -20.0], [1.0, 2.0, 3.0]) == (look = 2, conclusion = :upper)
    @test_throws ArgumentError monitor(test, [0.0], [1.0, 2.0])
    @test_throws ArgumentError TriangularTest(-1, 0.2)
end

@testset "A look with no information does not stop a trial" begin
    none = score_statistics(ArmCounts(0, 50, 0, 50))
    @test none == (z = 0.0, v = 0.0)
    later = score_statistics(ArmCounts(1, 100, 12, 100))
    for boundary in (OneSidedRepeatedTest(0.025), TriangularTest(6.399, 0.2105))
        result = monitor(boundary, [none.z, later.z], [none.v, later.v])
        @test result.look == 2
    end
    @test monitor(OneSidedRepeatedTest(0.025), [0.0], [0.0]) ==
        (look = 1, conclusion = :continue)
end

@testset "Score statistics of a large trial" begin
    # Exact values in arbitrary precision: the integer products pass the
    # range of Int64 at these sizes.
    for (ci, cc, per_arm) in ((2000, 3000, 100_000), (20_000, 30_000, 100_000), (3, 7, 5_000_000))
        n_i, n_c, n = big(per_arm), big(per_arm), big(2 * per_arm)
        cases = big(ci + cc)
        z = (n_i * cc - n_c * ci) / n
        v = n_i * n_c * cases * (n - cases) / n^3
        stats = score_statistics(ArmCounts(ci, per_arm, cc, per_arm))
        @test stats.z ≈ Float64(z) rtol = 1.0e-12
        @test stats.v ≈ Float64(v) rtol = 1.0e-12
    end
end

@testset "Looks with almost no information between them" begin
    boundary = OneSidedRepeatedTest(0.025)
    # A second look that adds almost no information changes the test little,
    # so the result stays within a narrow band above the test without it.
    without = stopping_distribution(boundary, [10.0, 20.0])
    power(d) = sum(d.probability[d.conclusion .== :upper])
    for gap in (1.0e-3, 1.0e-4)
        close = stopping_distribution(boundary, [10.0, 10.0 + gap, 20.0])
        @test sum(close.probability) ≈ 1 atol = 1.0e-6
        @test all(>=(0), close.probability)
        @test power(without) <= power(close) <= power(without) + 0.002
    end
    # Against simulated Brownian paths at the three looks.
    rng = StableRNG(11)
    information = [10.0, 10.0001, 20.0]
    n = 400_000
    stopped = 0
    for _ in 1:n
        z = 0.0
        previous = 0.0
        for v in information
            z += sqrt(v - previous) * randn(rng)
            previous = v
            if z >= quantile(Normal(), 0.975) * sqrt(v)
                stopped += 1
                break
            end
        end
    end
    @test power(stopping_distribution(boundary, information)) ≈ stopped / n atol = 0.001
    # Looks too close for the integration to resolve are refused.
    refused = try
        stopping_distribution(boundary, [10.0, 10.0 + 1.0e-9, 20.0])
    catch err
        err
    end
    @test refused isa ArgumentError
    @test occursin("an information of 10.0 ", refused.msg)
end
