using DataFrames
using Random

@testset "arm_counts" begin
    df = DataFrame(
        arm = ["intervention", "intervention", "control", "control", "control", missing, "other"],
        infected = [true, false, true, true, false, true, true],
        index = [missing, false, true, false, missing, false, false]
    )
    @test arm_counts(df) == ArmCounts(1, 2, 2, 3)
    @test arm_counts(df; exclude = :index) == ArmCounts(1, 2, 1, 2)

    symbols = DataFrame(group = [:a, :b, :b], case = [true, true, false])
    @test arm_counts(symbols; arm = :group, outcome = :case, intervention = :a, control = "b") ==
        ArmCounts(1, 1, 1, 2)

    @test_throws ArgumentError ArmCounts(3, 2, 0, 1)
    @test_throws ArgumentError ArmCounts(0, 2, -1, 1)
end

@testset "arm_counts at many analysis times" begin
    rng = Xoshiro(3)
    n = 300
    times = [0.0, 1.0, 3.5, 10.0, 25.0, 60.0, 100.0, Inf]
    event_time = [rand(rng) < 0.4 ? round(60 * rand(rng); digits = 1) : NaN for _ in 1:n]
    event_time[1:3] .= [10.0, 0.0, 25.0]
    table = DataFrame(
        arm = rand(rng, ["intervention", "control", "other"], n),
        event_time = event_time, cluster = rand(rng, 1:12, n), eligible = true,
        enrolment_time = round.(20 .* rand(rng, n); digits = 1),
        intervention_time = rand(rng, [5.0, 10.0, 20.0], n),
        excluded = rand(rng, [true, false, missing], n)
    )
    reference(design; kwargs...) = [
        arm_counts(trial_data(table, design; analysis_time = t, kwargs...); outcome = :event)
            for t in times
    ]
    for (design, kwargs) in (
            (IndividuallyRandomised(), (; end_of_follow_up = 70.0)),
            (IndividuallyRandomised(), (; count_from = 10.0, end_of_follow_up = 50.0, exclude = :excluded)),
            (IndividuallyRandomised(control_intervention_time = 40.0), (; end_of_follow_up = 50.0)),
            (ClusterRandomised(), (; count_from = 3.0, end_of_follow_up = 80.0)),
            (RingTrial(), (; count_until = 40.0)),
            (RingTrial(), (; count_from = 0.0, count_until = 15.0, exclude = :excluded)),
            (SteppedWedge(steps = 3, step_length = 10.0), (; end_of_follow_up = 55.0)),
            (SteppedWedge(steps = 3, step_length = 10.0), (; count_from = 5.0, start = 2.0, end_of_follow_up = 55.0)),
        )
        @test arm_counts(table, design, times; kwargs...) == reference(design; kwargs...)
    end
    @test arm_counts(table, IndividuallyRandomised(), Float64[]; end_of_follow_up = 50.0) == ArmCounts[]
    @test_throws ArgumentError arm_counts(table, IndividuallyRandomised(), times; count_from = -1.0)
    @test_throws ArgumentError arm_counts(table, IndividuallyRandomised(), times)
end
