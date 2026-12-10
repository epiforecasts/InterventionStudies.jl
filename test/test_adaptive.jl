using StableRNGs

@testset "adaptive trials" begin
    @test_throws ArgumentError FixedAllocation(1.0)
    @test_throws ArgumentError AdaptiveTrial(enrolment_rate = 0, enrolment_end = 10)

    rng = StableRNG(4)
    better = (cases = (intervention = 5, control = 30), person_time = (intervention = 1000.0, control = 1000.0))
    @test InterventionStudies.allocation_probability(ThompsonAllocation(), rng, better) == 0.9
    even = (cases = (intervention = 0, control = 0), person_time = (intervention = 0.0, control = 0.0))
    @test InterventionStudies.allocation_probability(ThompsonAllocation(), rng, even) ≈ 0.5 atol = 0.05
end
