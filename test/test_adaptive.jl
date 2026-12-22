using Distributions
using StableRNGs

@testset "adaptive trials" begin
    @test_throws ArgumentError FixedAllocation(1.0)
    @test_throws ArgumentError AdaptiveTrial(enrolment_rate = 0, enrolment_end = 10)

    @test !(AdaptiveTrial <: AbstractDesign)
    trial = AdaptiveTrial(enrolment_rate = 1, enrolment_end = 10)
    @test_throws MethodError AdaptiveTrial(FixedAllocation(), 7, -1.0, 5, 0, 1.0)
    @test_throws ArgumentError trial_data([(; arm = :control)], trial)
    @test_throws ArgumentError arm_counts([(; arm = :control)], trial, [1.0])
    @test_throws ArgumentError InterventionStudies.allocation_unit(trial)
    @test_throws ArgumentError InterventionStudies.assign(trial, StableRNG(1))
    @test_throws ArgumentError InterventionStudies.analysis_data([(; arm = :control)], trial)
    @test_throws ArgumentError InterventionStudies.group_sequential([(; arm = :control)], trial, nothing)
    @test_throws ArgumentError InterventionStudies.permutation_test(
        StableRNG(1), [(; arm = :control)], trial, nothing
    )
    @test_throws ArgumentError add_design(nothing, trial, nothing)
    @test_throws MethodError IndividuallyRandomised(0.5, 0.0, Inf, 1.0)
    @test_throws MethodError RSIHRAllocation((0.1, 0.9))
    @test_throws ArgumentError RecurrentIllness(-1.0)
    @test_throws ArgumentError ImmunisingIllness([0.1, NaN])

    rng = StableRNG(4)
    better = (cases = (intervention = 5, control = 30), person_time = (intervention = 1000.0, control = 1000.0))
    @test InterventionStudies.allocation_probability(ThompsonAllocation(), rng, better) == 0.9
    even = (cases = (intervention = 0, control = 0), person_time = (intervention = 0.0, control = 0.0))
    @test InterventionStudies.allocation_probability(ThompsonAllocation(), rng, even) ≈ 0.5 atol = 0.05

    summary(cases, participants; day = 50) = (
        cases = (intervention = cases[1], control = cases[2]),
        participants = (intervention = participants[1], control = participants[2]),
        person_time = (intervention = 0.0, control = 0.0), day = day,
    )
    probability(rule, s) = InterventionStudies.allocation_probability(rule, rng, s)

    # The example of Johnson et al. (2022): 20% of the intervention arm and
    # 80% of the control arm are cases. The RSIHR rule allocates two to one, and
    # the Neyman rule equally because the variances are equal.
    example = summary((20, 80), (100, 100))
    @test probability(RSIHRAllocation(), example) ≈ 2 / 3
    @test probability(NeymanAllocation(), example) ≈ 0.5
    @test probability(RSIHRAllocation(bounds = (0.4, 0.6)), example) == 0.6
    # Effective counts need not be whole numbers.
    weighted = summary((2.5, 12.25), (200.5, 190.0))
    p1, p0 = 1 - 2.5 / 200.5, 1 - 12.25 / 190.0
    @test probability(RSIHRAllocation(), weighted) ≈ sqrt(p1) / (sqrt(p1) + sqrt(p0))
    @test probability(NeymanAllocation(), weighted) ≈
        sqrt(p1 * (1 - p1)) / (sqrt(p1 * (1 - p1)) + sqrt(p0 * (1 - p0)))
    # The Neyman rule puts more participants in the arm with the larger variance.
    @test probability(NeymanAllocation(), weighted) < 0.5 < probability(RSIHRAllocation(), weighted)
    @test probability(NeymanAllocation(bounds = (0.4, 0.6)), weighted) == 0.4
    for rule in (RSIHRAllocation(), NeymanAllocation())
        @test probability(rule, adaptive_summary(Bool[], Float64[], Float64[], 0, AdaptiveTrial(enrolment_rate = 1, enrolment_end = 10))) == 0.5
        @test probability(rule, summary((0, 0), (10, 0))) == 0.5
    end
    @test probability(NeymanAllocation(), summary((0, 3), (10, 10))) == 0.5
    @test probability(RSIHRAllocation(), summary((10, 10), (10, 10))) == 0.5
    # An arm in which every participant so far is a case stays open by default.
    lost = summary((2, 0), (2, 5))
    @test probability(RSIHRAllocation(), lost) == 0.1
    @test probability(RSIHRAllocation(), summary((0, 1), (5, 1))) == 0.9
    @test probability(RSIHRAllocation(bounds = (0, 1)), lost) == 0.0
    @test probability(NeymanAllocation(), summary((1, 50), (1000, 100))) == 0.1
    for rule in (RSIHRAllocation(), NeymanAllocation(), ThompsonAllocation(outcome = BinaryOutcome()))
        @test_throws ArgumentError probability(rule, summary((3, 0), (2, 5)))
    end
    @test_throws ArgumentError RSIHRAllocation(bounds = (0.6, 0.4))
    @test_throws ArgumentError NeymanAllocation(bounds = (-0.1, 0.4))

    # With no data in the control arm its posterior is uniform. The
    # probability of superiority is then one minus the posterior mean of the
    # probability of a case in the intervention arm, (1 + n - cases) / (2 + n).
    binary = BinaryOutcome()
    superiority(s; kwargs...) = probability_of_superiority(rng, s; outcome = binary, kwargs...)
    one_arm = summary((3, 0), (10, 0))
    @test superiority(one_arm; draws = 200_000) ≈ 8 / 12 atol = 0.005
    # For Beta(1, 2) against Beta(2, 1), P(p1 < p0) = 5 / 6.
    one_each = summary((0, 1), (1, 1))
    @test superiority(one_each; draws = 200_000) ≈ 5 / 6 atol = 0.005
    @test_throws ArgumentError superiority(summary((3, 0), (2, 0)))
    @test_throws ArgumentError superiority(one_each; draws = 0)
    # With rates, Gamma(1, 1) against Gamma(2, 1): P(r1 < r0) = 3 / 4.
    rates = (
        cases = (intervention = 0, control = 1), participants = (intervention = 1, control = 1),
        person_time = (intervention = 0.0, control = 0.0), day = 0,
    )
    @test probability_of_superiority(rng, rates; draws = 200_000) ≈ 3 / 4 atol = 0.005
    # P(r1 < r0) = cdf(Beta(2, 2), 2 / 6) = 7 / 27
    timed = (
        cases = (intervention = 1, control = 1), participants = (intervention = 1, control = 1),
        person_time = (intervention = 1.0, control = 3.0), day = 0,
    )
    @test InterventionStudies.arm_posterior(RateOutcome(), timed, :control) == Gamma(2, 1 / 4)
    @test InterventionStudies.arm_posterior(RateOutcome(), timed, :intervention) == Gamma(2, 1 / 2)
    @test probability_of_superiority(rng, timed; draws = 200_000) ≈ 7 / 27 atol = 0.005
    wide = (0.0, 1.0)
    thompson(; kwargs...) = ThompsonAllocation(; outcome = binary, bounds = wide, draws = 200_000, kwargs...)
    @test probability(thompson(exponent = 1), one_each) ≈ 5 / 6 atol = 0.005
    @test probability(thompson(exponent = 0), one_each) == 0.5
    @test probability(ThompsonAllocation(outcome = binary), summary((5, 30), (1000, 1000))) == 0.9
    q = 5 / 6
    @test probability(thompson(), one_each) ≈ sqrt(q) / (sqrt(q) + sqrt(1 - q)) atol = 0.005
    # An exponent that grows with the share of the trial that has passed, as
    # in Johnson et al. (2022): no adaptation on day 0, and the posterior
    # probability itself from the expected end.
    by_day = thompson(exponent = s -> min(s.day / 100, 1))
    @test probability(by_day, summary((0, 1), (1, 1); day = 0)) == 0.5
    @test probability(by_day, summary((0, 1), (1, 1); day = 25)) ≈
        q^0.25 / (q^0.25 + (1 - q)^0.25) atol = 0.005
    @test probability(by_day, summary((0, 1), (1, 1); day = 100)) ≈ q atol = 0.005
    @test probability(by_day, summary((0, 1), (1, 1); day = 150)) ≈ q atol = 0.005
    # The schedule of Thall and Wathen (2007): the participants so far over
    # twice the planned number.
    by_size = thompson(exponent = s -> sum(s.participants) / (2 * 4))
    @test probability(by_size, one_each) ≈ q^0.25 / (q^0.25 + (1 - q)^0.25) atol = 0.005
    @test_throws ArgumentError ThompsonAllocation(exponent = -1)
    @test_throws ArgumentError ThompsonAllocation(draws = 0)
    @test_throws ArgumentError ThompsonAllocation(bounds = (0.6, 0.4))
    @test_throws ArgumentError probability(thompson(exponent = s -> -1.0), one_each)

    # The summary of an adaptive trial counts the participants whose cases
    # count by the day of the update.
    s = adaptive_summary([true, true, false, false], [0.0, 8.0, 0.0, 1.0], [5.0, Inf, Inf, 2.0], 10, AdaptiveTrial(enrolment_rate = 1, enrolment_end = 10, count_from = 3))
    @test s.participants == (intervention = 1, control = 1)
    @test s.cases == (intervention = 1, control = 0)
    @test s.day == 10

    s = adaptive_summary([true, false], [0.0, 0.0], [8.0, 4.0], 10, AdaptiveTrial(enrolment_rate = 1, enrolment_end = 10, follow_up = 5))
    @test s.cases == (intervention = 0, control = 1)
    @test s.person_time == (intervention = 5.0, control = 4.0)
    @test_throws ArgumentError AdaptiveTrial(enrolment_rate = 1, enrolment_end = 10, count_from = 5, follow_up = 5)
end
