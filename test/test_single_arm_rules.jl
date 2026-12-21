using DataFrames
using StableRNGs

# A rule written as one outside the package would be: stop for success at a
# fixed number of successes, or at the maximum size.
struct SuccessCount <: AbstractSingleArmRule
    needed::Int
    maximum::Int
end
InterventionStudies.maximum_size(rule::SuccessCount) = rule.maximum
function InterventionStudies.conclusion(rule::SuccessCount, successes, n)
    successes >= rule.needed && return :success
    return n >= rule.maximum ? :failure : :continue
end

struct NeverStops <: AbstractSingleArmRule end
InterventionStudies.maximum_size(::NeverStops) = 3
InterventionStudies.conclusion(::NeverStops, successes, n) = :continue

probability(distribution, conclusion) =
    sum(distribution.probability[distribution.conclusion .== conclusion])

# The single-arm rules of Cooper et al. (2015).
phase_two() = ThreeConclusionRule(;
    upper = StoppingLine(7.117, 0.7034; from = 24),
    middle_upper = StoppingLine(-7.117, 0.797; from = 52),
    middle_lower = StoppingLine(7.117, 0.5164; from = 52),
    lower = StoppingLine(-7.117, 0.6099; from = 12), maximum = 140
)
confirmatory() = SingleArmFutility(StoppingLine(-5.2425, 0.7747), 132)

@testset "exact stopping distribution of a single-arm rule" begin
    # Stopping at the third success is a negative binomial; fewer than three
    # successes in ten is a binomial tail.
    rule, p = SuccessCount(3, 10), 0.3
    distribution = stopping_distribution(rule, p)
    for n in 3:10
        row = distribution[(distribution.n .== n) .& (distribution.conclusion .== :success), :]
        @test only(row.probability) ≈ binomial(n - 1, 2) * p^3 * (1 - p)^(n - 3)
    end
    @test probability(distribution, :failure) ≈ sum(binomial(10, k) * p^k * (1 - p)^(10 - k) for k in 0:2)
    @test sum(distribution.probability) ≈ 1
    @test monitor(rule, [false, true, true, false, true, true]) == (n = 5, conclusion = :success)
    @test monitor(rule, [false, true]) == (n = 2, conclusion = :continue)
    @test monitor(rule, falses(12)) == (n = 10, conclusion = :failure)
    @test_throws ArgumentError stopping_distribution(rule, 1.5)
    @test_throws ArgumentError stopping_distribution(NeverStops(), 0.5)
end

@testset "single-arm rules of Cooper et al. (2015)" begin
    rule = phase_two()
    # The whole-number boundaries in the code published with the paper.
    @test InterventionStudies.conclusion(rule, 24, 24) === :upper
    @test InterventionStudies.conclusion(rule, 23, 24) === :continue
    @test InterventionStudies.conclusion(rule, 23, 23) === :continue
    @test InterventionStudies.conclusion(rule, 0, 12) === :lower
    @test InterventionStudies.conclusion(rule, 0, 11) === :continue
    @test InterventionStudies.conclusion(rule, 34, 52) === :middle
    @test InterventionStudies.conclusion(rule, 33, 52) === :continue
    @test InterventionStudies.conclusion(rule, 35, 52) === :continue
    @test InterventionStudies.conclusion(rule, 44, 52) === :upper
    @test InterventionStudies.conclusion(rule, 24, 52) === :lower
    # No whole number lies between the middle lines after 54 outcomes.
    @test all(InterventionStudies.conclusion(rule, s, 54) === :continue for s in 26:45)
    @test InterventionStudies.conclusion(rule, 72, 100) === :middle
    @test InterventionStudies.conclusion(rule, 73, 100) === :continue
    @test InterventionStudies.conclusion(rule, 59, 100) === :middle
    @test InterventionStudies.conclusion(rule, 58, 100) === :continue
    @test InterventionStudies.conclusion(rule, 105, 140) === :middle

    # The probabilities the paper designs the rules to give.
    @test probability(stopping_distribution(rule, 0.5), :lower) ≈ 0.9 atol = 1.0e-3
    @test probability(stopping_distribution(rule, 2 / 3), :middle) ≈ 0.95 atol = 1.0e-3
    @test probability(stopping_distribution(rule, 0.8), :upper) ≈ 0.9 atol = 0.01
    futility = confirmatory()
    @test probability(stopping_distribution(futility, 0.8), :completed) ≈ 0.9 atol = 2.0e-3
    @test probability(stopping_distribution(futility, 2 / 3), :completed) ≈ 0.025 atol = 2.0e-3

    # Against simulated trials.
    rng = StableRNG(8)
    reps = 100_000
    for (rule, p) in ((rule, 0.6), (rule, 0.75), (futility, 0.75))
        exact = stopping_distribution(rule, p)
        results = [monitor(rule, rand(rng, InterventionStudies.maximum_size(rule)) .< p) for _ in 1:reps]
        for reached in unique(exact.conclusion)
            @test count(r -> r.conclusion === reached, results) / reps ≈
                probability(exact, reached) atol = 5.0e-3
        end
        @test sum(r.n for r in results) / reps ≈ sum(exact.n .* exact.probability) rtol = 0.01
        @test sum(exact.probability) ≈ 1
    end
    # A line that meets whole numbers: it is 1 at n = 2 and 2 at n = 4.
    whole = SingleArmFutility(StoppingLine(0.0, 0.5; from = 2), 10)
    @test InterventionStudies.conclusion(whole, 2, 4) === :lower
    @test InterventionStudies.conclusion(whole, 3, 4) === :continue
    @test InterventionStudies.conclusion(whole, 0, 1) === :continue
    @test InterventionStudies.conclusion(whole, 6, 10) === :completed
    @test_throws ArgumentError StoppingLine(1.0, 0.5; from = 0)
    @test_throws ArgumentError SingleArmFutility(StoppingLine(1.0, 0.5), 0)
end
