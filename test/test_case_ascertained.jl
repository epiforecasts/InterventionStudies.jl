using DataFrames
using StableRNGs

@testset "case-ascertained household data" begin
    table = DataFrame(
        household = [1, 1, 1, 1, 2, 2, 3, 3],
        vaccinated = [false, true, false, true, true, false, false, true],
        event_time = [2.0, 2.5, 6.0, NaN, NaN, NaN, 30.0, 31.0],
    )
    data = case_ascertained_data(
        StableRNG(1), table; arm = :vaccinated, coprimary_window = 1.0,
        follow_up = 10.0, stop = 20.0
    )
    # Household 1: the case at 2.5 is co-primary, the case at 6 is secondary
    # and the last contact stays well. Household 2 has no case, and the index
    # case of household 3 falls after `stop`.
    @test data.cluster == [1, 1]
    @test data.arm == ["control", "intervention"]
    @test data.event == [true, false]
    @test data.time == [3.0, 10.0]
    @test nrow(case_ascertained_data(StableRNG(1), table; arm = :vaccinated, follow_up = 10.0, ascertainment = 0.0)) == 0
    @test_throws ArgumentError case_ascertained_data(StableRNG(1), table; follow_up = 0.0)

    # Without groups to compare, every contact followed is kept.
    unlabelled = case_ascertained_data(
        StableRNG(1), table; arm = nothing, coprimary_window = 1.0,
        follow_up = 10.0, stop = 20.0
    )
    @test propertynames(unlabelled) == [:cluster, :time, :event]
    @test unlabelled.event == data.event
    labelled = DataFrame(household = [1, 1, 1], group = ["control", "other", "intervention"], event_time = [1.0, 2.0, NaN])
    @test nrow(case_ascertained_data(StableRNG(1), labelled; arm = :group, follow_up = 10.0)) == 1
    @test nrow(case_ascertained_data(StableRNG(1), labelled; arm = nothing, follow_up = 10.0)) == 2
end
