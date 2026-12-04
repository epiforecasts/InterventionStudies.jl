using DataFrames

@testset "IndividuallyRandomised" begin
    d = IndividuallyRandomised()
    @test d.allocation == 0.5 && d.vaccination_time == 0 && d.control_vaccination_time == Inf
    @test_throws ArgumentError IndividuallyRandomised(allocation = 1.0)
    @test_throws ArgumentError IndividuallyRandomised(vaccination_time = 5, control_vaccination_time = 5)
end

@testset "trial_data by hand" begin
    table = DataFrame(
        arm = ["vaccine", "control", "control", "vaccine", "other", missing, "control"],
        event_time = [3.0, 12.0, NaN, 0.5, 2.0, 2.0, missing],
        index = [false, false, false, false, false, false, true],
    )
    design = IndividuallyRandomised()
    data = trial_data(table, design; count_from = 1.0, end_of_follow_up = 10.0, exclude = :index)
    # The vaccine case at 0.5 is before follow-up starts, the "other" and
    # missing arms and the index case are left out.
    @test data.arm == ["vaccine", "control", "control"]
    @test data.time == [2.0, 9.0, 9.0]
    @test data.event == [true, false, false]

    deferred = IndividuallyRandomised(control_vaccination_time = 8.0)
    data = trial_data(table, deferred; end_of_follow_up = 10.0, exclude = :index)
    @test data.time == [3.0, 8.0, 8.0, 0.5]
    @test data.event == [true, false, false, true]

    @test_throws ArgumentError trial_data(table, design)
    @test_throws ArgumentError trial_data(table, design; end_of_follow_up = 1.0, count_from = 2.0)
    @test_throws ArgumentError trial_data(table, design; end_of_follow_up = 1.0, count_from = -1.0)
end
