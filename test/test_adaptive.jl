using StableRNGs

@testset "adaptive trials" begin
    @test_throws ArgumentError FixedAllocation(1.0)
    @test_throws ArgumentError AdaptiveTrial(enrolment_rate = 0, enrolment_end = 10)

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
    # 80% of the control arm are cases. Rosenberger allocates two to one, and
    # the Neyman rule equally because the variances are equal.
    example = summary((20, 80), (100, 100))
    @test probability(RosenbergerAllocation(), example) ≈ 2 / 3
    @test probability(NeymanAllocation(), example) ≈ 0.5
    @test probability(RosenbergerAllocation(bounds = (0.4, 0.6)), example) == 0.6
    # Effective counts need not be whole numbers.
    weighted = summary((2.5, 12.25), (200.5, 190.0))
    p1, p0 = 1 - 2.5 / 200.5, 1 - 12.25 / 190.0
    @test probability(RosenbergerAllocation(), weighted) ≈ sqrt(p1) / (sqrt(p1) + sqrt(p0))
    @test probability(NeymanAllocation(), weighted) ≈
        sqrt(p1 * (1 - p1)) / (sqrt(p1 * (1 - p1)) + sqrt(p0 * (1 - p0)))
    # The Neyman rule puts more participants in the arm with the larger variance.
    @test probability(NeymanAllocation(), weighted) < 0.5 < probability(RosenbergerAllocation(), weighted)
    @test probability(NeymanAllocation(bounds = (0.4, 0.6)), weighted) == 0.4
    for rule in (RosenbergerAllocation(), NeymanAllocation())
        @test probability(rule, InterventionStudies._empty_summary()) == 0.5
        @test probability(rule, summary((0, 0), (10, 0))) == 0.5
    end
    @test probability(NeymanAllocation(), summary((0, 3), (10, 10))) == 0.5
    @test probability(RosenbergerAllocation(), summary((10, 10), (10, 10))) == 0.5
    # An arm in which every participant so far is a case stays open by default.
    lost = summary((2, 0), (2, 5))
    @test probability(RosenbergerAllocation(), lost) == 0.1
    @test probability(RosenbergerAllocation(), summary((0, 1), (5, 1))) == 0.9
    @test probability(RosenbergerAllocation(bounds = (0, 1)), lost) == 0.0
    @test probability(NeymanAllocation(), summary((1, 50), (1000, 100))) == 0.1
    for rule in (RosenbergerAllocation(), NeymanAllocation(), BinaryThompsonAllocation())
        @test_throws ArgumentError probability(rule, summary((3, 0), (2, 5)))
    end
    @test_throws ArgumentError RosenbergerAllocation(bounds = (0.6, 0.4))
    @test_throws ArgumentError NeymanAllocation(bounds = (-0.1, 0.4))

    # With no data in the control arm its posterior is uniform. The
    # probability that the intervention arm is better is then the posterior
    # mean of the intervention arm, (1 + n - cases) / (2 + n).
    one_arm = summary((3, 0), (10, 0))
    @test probability_intervention_better(rng, one_arm; draws = 200_000) ≈ 8 / 12 atol = 0.005
    # For Beta(2, 1) against Beta(1, 2), P(p1 > p0) = 5 / 6.
    one_each = summary((0, 1), (1, 1))
    @test probability_intervention_better(rng, one_each; draws = 200_000) ≈ 5 / 6 atol = 0.005
    @test_throws ArgumentError probability_intervention_better(rng, summary((3, 0), (2, 0)))
    wide = (0.0, 1.0)
    @test probability(BinaryThompsonAllocation(bounds = wide, draws = 200_000), one_each) ≈ 5 / 6 atol = 0.005
    @test probability(BinaryThompsonAllocation(), summary((5, 30), (1000, 1000))) == 0.9
    q = 5 / 6
    @test probability(BinaryThompsonAllocation(exponent = 0.5, bounds = wide, draws = 200_000), one_each) ≈
        sqrt(q) / (sqrt(q) + sqrt(1 - q)) atol = 0.005
    # The exponent of the tuned rule is the share of the trial that has
    # passed: no adaptation on day 0, and plain Thompson sampling from the
    # expected end.
    tuned = TunedThompsonAllocation(duration = 100, bounds = wide, draws = 200_000)
    @test probability(tuned, summary((0, 1), (1, 1); day = 0)) == 0.5
    @test probability(tuned, summary((0, 1), (1, 1); day = 25)) ≈
        q^0.25 / (q^0.25 + (1 - q)^0.25) atol = 0.005
    @test probability(tuned, summary((0, 1), (1, 1); day = 100)) ≈ q atol = 0.005
    @test probability(tuned, summary((0, 1), (1, 1); day = 150)) ≈ q atol = 0.005
    @test_throws ArgumentError TunedThompsonAllocation(duration = 0)

    # The summary of an adaptive trial counts the participants whose cases
    # count by the day of the update.
    s = InterventionStudies._summary([true, true, false, false], [0.0, 8.0, 0.0, 1.0], [5.0, Inf, Inf, 2.0], 10, 3)
    @test s.participants == (intervention = 1, control = 1)
    @test s.cases == (intervention = 1, control = 0)
    @test s.day == 10
end
