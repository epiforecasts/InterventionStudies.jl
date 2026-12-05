using Distributions
using StableRNGs

@testset "sequential boundaries" begin
    @test only(sequential_boundaries([1.0])) ≈ quantile(Normal(), 0.975) atol = 1.0e-6
    @test_throws ArgumentError sequential_boundaries([0.5, 0.4, 1.0])
    @test_throws ArgumentError sequential_boundaries([0.5, 0.9])
    # Five equally spaced looks, as tabulated by gsDesign and ldbounds.
    @test sequential_boundaries([0.2, 0.4, 0.6, 0.8, 1.0]) ≈
        [4.877, 3.357, 2.68, 2.29, 2.031] atol = 2.0e-3

    # Simulated z-statistics of a trial with no effect, from independent
    # increments of a Brownian motion: the share stopping by each look should
    # match the alpha spent by then.
    rng = StableRNG(13)
    t = [0.2, 0.4, 0.6, 0.8, 1.0]
    reps = 400_000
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
        spent = [2 * InterventionStudies.alpha_spent(spending, tk, 0.025) for tk in t]
        @test stopped_by ./ reps ≈ spent atol = 1.0e-3
    end
end

@testset "z_statistic" begin
    z, se = -2.5, 0.3
    estimate = (
        effect = 1 - exp(z * se), lower = 1 - exp(z * se + 1.959963984540054 * se),
        upper = 1 - exp(z * se - 1.959963984540054 * se),
    )
    @test z_statistic(estimate) ≈ z
end
