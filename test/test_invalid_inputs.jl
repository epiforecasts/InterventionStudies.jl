using DataFrames
using StableRNGs

@testset "Unknown times and missing clusters are errors" begin
    rings = DataFrame(
        arm = ["intervention", "control"], cluster = [1, 2],
        enrolment_time = [NaN, 0.0], event_time = [5.0, NaN]
    )
    @test_throws "enrolment_time" trial_data(rings, RingTrial(); count_from = 0.0, count_until = 10.0)
    @test_throws "enrolment_time" arm_counts(rings, RingTrial(), [5.0]; count_from = 0.0, count_until = 10.0)
    # People without an arm may have an unknown enrolment time.
    rings.arm[1] = "other"
    @test nrow(trial_data(rings, RingTrial(); count_from = 0.0, count_until = 10.0)) == 1

    wedge = DataFrame(cluster = [1, 2], intervention_time = [NaN, 5.0], event_time = [NaN, 1.0])
    design = SteppedWedge(steps = 1, step_length = 5.0)
    @test_throws "intervention_time" trial_data(wedge, design; end_of_follow_up = 10.0)
    @test_throws "intervention_time" arm_counts(wedge, design, [5.0]; end_of_follow_up = 10.0)

    homes = DataFrame(household = [1, 1, 1], vaccinated = [true, false, true], event_time = [Inf, 1.0, NaN])
    infinite = case_ascertained_data(StableRNG(1), homes; arm = :vaccinated, follow_up = 10.0)
    @test nrow(infinite) == 2
    @test !any(infinite.event)
    unhoused = DataFrame(household = fill(missing, 3), vaccinated = [true, false, true], event_time = [1.0, 2.0, NaN])
    @test_throws "household" case_ascertained_data(StableRNG(1), unhoused; arm = :vaccinated, follow_up = 10.0)

    data = DataFrame(arm = ["intervention", "control", "control"], cluster = [1, 2, missing], event = [true, false, true])
    @test_throws "cluster" estimate_effect(ClusterRiskRatio(), data)

    people = DataFrame(id = [11, 12], vaccinated = [true, false])
    tests = DataFrame(person = [11, 12], time = [1.0, 2.0], test_positive = [true, true])
    @test_throws "person" cohort_data(people, tests; stop = 10.0)
end
