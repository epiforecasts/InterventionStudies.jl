using Distributions
using StableRNGs

@testset "sequential boundaries" begin
    @test only(sequential_boundaries([1.0])) ≈ quantile(Normal(), 0.975) atol = 1.0e-6
    @test_throws ArgumentError sequential_boundaries([0.5, 0.4, 1.0])
    @test_throws ArgumentError sequential_boundaries([0.5, 0.9])
    # Five equally spaced looks, as tabulated by gsDesign and ldbounds.
    @test sequential_boundaries([0.2, 0.4, 0.6, 0.8, 1.0]) ≈
        [4.877, 3.357, 2.68, 2.29, 2.031] atol = 2.0e-3
    pocock = sequential_boundaries([0.2, 0.4, 0.6, 0.8, 1.0]; spending = PocockSpending())
    @test first(pocock) ≈ quantile(Normal(), 1 - (0.05 / 2) * log(1 + (exp(1) - 1) * 0.2)) atol = 1.0e-6
    @test first(pocock) ≈ 2.43798 atol = 1.0e-4
    @test pocock ≈ [2.43798, 2.42681, 2.41019, 2.39665, 2.38598] atol = 1.0e-4

    # Simulated z-statistics of a trial with no effect, from independent
    # increments of a Brownian motion: the share stopping by each look should
    # match the alpha spent by then.
    rng = StableRNG(13)
    t = [0.2, 0.4, 0.6, 0.8, 1.0]
    reps = 400_000
    spent_by(::OBrienFlemingSpending, t) = 2 * (2 - 2 * cdf(Normal(), quantile(Normal(), 1 - 0.025 / 2) / sqrt(t)))
    spent_by(::PocockSpending, t) = 0.05 * log(1 + (exp(1) - 1) * t)
    for spending in (OBrienFlemingSpending(), PocockSpending())
        b = sequential_boundaries(t; spending)
        stopped_by = zeros(length(t))
        for _ in 1:reps
            s, previous = 0.0, 0.0
            for k in eachindex(t)
                s += sqrt(t[k] - previous) * randn(rng)
                previous = t[k]
                if abs(s / sqrt(t[k])) >= b[k]
                    stopped_by[k:end] .+= 1
                    break
                end
            end
        end
        spent = [spent_by(spending, tk) for tk in t]
        @test stopped_by ./ reps ≈ spent atol = 1.0e-3
    end
end

@testset "grid must be odd" begin
    t = [0.5, 1.0]
    @test_throws ArgumentError sequential_boundaries(t; grid = 200)
    @test_throws ArgumentError crossing_probability([2.5, 2.0], t; grid = 200)
    @test sequential_boundaries(t; grid = 201) ≈ sequential_boundaries(t; grid = 2001) atol = 1.0e-3
end

@testset "z_statistic" begin
    z, se = -2.5, 0.3
    estimate = (
        effect = 1 - exp(z * se), lower = 1 - exp(z * se + 1.959963984540054 * se),
        upper = 1 - exp(z * se - 1.959963984540054 * se),
    )
    @test z_statistic(estimate) ≈ z
end

@testset "crossing probability" begin
    t = collect(1:20) ./ 20
    # Repeated testing at 20 equally spaced looks: two-sided at the 5% level
    # at each look gives about 0.25 overall, the figure Brittain and Proschan
    # (2016) quote for one-sided tests at the 5% level, which give about 0.21.
    rng = StableRNG(14)
    reps = 200_000
    two_sided = one_sided = 0
    for _ in 1:reps
        s = 0.0
        crossed_two = crossed_one = false
        for k in 1:20
            s += sqrt(1 / 20) * randn(rng)
            z = s / sqrt(t[k])
            crossed_two |= abs(z) >= 1.959963984540054
            crossed_one |= z >= 1.6448536269514722
        end
        two_sided += crossed_two
        one_sided += crossed_one
    end
    @test crossing_probability(fill(1.959963984540054, 20), t) ≈ two_sided / reps atol = 3.0e-3
    @test two_sided / reps ≈ 0.25 atol = 0.01
    @test one_sided / reps ≈ 0.21 atol = 0.01
    # The boundaries from a spending function spend exactly alpha.
    b = sequential_boundaries([0.25, 0.5, 0.75, 1.0])
    @test crossing_probability(b, [0.25, 0.5, 0.75, 1.0]) ≈ 0.05 atol = 1.0e-6
    @test_throws ArgumentError crossing_probability([1.96], [0.5, 1.0])
    @test_throws ArgumentError crossing_probability([-1.0, 2.0], [0.5, 1.0])
end

@testset "looks very close together" begin
    reference = sequential_boundaries([0.5, 1.0])
    for gap in (1.0e-3, 1.0e-4, 1.0e-6)
        t = [0.5, 0.5 + gap, 1.0]
        b = sequential_boundaries(t)
        @test last(b) ≈ last(reference) atol = 2.0e-3
        @test last(b) >= last(reference) - 1.0e-6
        @test crossing_probability(b, t) ≈ 0.05 atol = 1.0e-4
    end
    @test_throws ArgumentError sequential_boundaries([0.5, 0.5 + 1.0e-8, 1.0])
    @test_throws ArgumentError crossing_probability([3.0, 3.0, 2.0], [0.5, 0.5 + 1.0e-8, 1.0])
end
