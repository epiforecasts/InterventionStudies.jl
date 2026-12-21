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
    # Without an id column, a contact is keyed by household and position.
    @test data.id == [(1, 3), (1, 4)]
    @test case_ascertained_data(
        StableRNG(1), transform(table, :household => (h -> 10 .* h .+ (1:8)) => :person);
        arm = :vaccinated, coprimary_window = 1.0, follow_up = 10.0, stop = 20.0, id = :person
    ).id == [13, 14]
    # Positions count excluded rows, so excluding one member keeps the key of
    # the others.
    @test case_ascertained_data(
        StableRNG(1), transform(table, :event_time => (t -> eachindex(t) .== 2) => :gone);
        arm = :vaccinated, follow_up = 10.0, stop = 20.0, exclude = :gone
    ).id == [(1, 3), (1, 4)]
    @test nrow(case_ascertained_data(StableRNG(1), table; arm = :vaccinated, follow_up = 10.0, ascertainment = 0.0)) == 0
    @test_throws ArgumentError case_ascertained_data(StableRNG(1), table; follow_up = 0.0)

    # Without groups to compare, every contact followed is kept.
    unlabelled = case_ascertained_data(
        StableRNG(1), table; arm = nothing, coprimary_window = 1.0,
        follow_up = 10.0, stop = 20.0
    )
    @test propertynames(unlabelled) == [:cluster, :id, :time, :event]
    @test unlabelled.event == data.event
    labelled = DataFrame(household = [1, 1, 1], group = ["control", "other", "intervention"], event_time = [1.0, 2.0, NaN])
    @test nrow(case_ascertained_data(StableRNG(1), labelled; arm = :group, follow_up = 10.0)) == 1
    @test nrow(case_ascertained_data(StableRNG(1), labelled; arm = nothing, follow_up = 10.0)) == 2
end

@testset "households are ascertained from streams of their own" begin
    table = DataFrame(
        household = repeat(1:100; inner = 2), vaccinated = repeat([true, false], 100),
        event_time = repeat([1.0, 5.0], 100)
    )
    draw(table) = case_ascertained_data(
        StableRNG(2), table; arm = :vaccinated, follow_up = 10.0, ascertainment = 0.5
    ).cluster
    base = draw(table)
    @test 0 < length(base) < 100
    # A household without a case is never brought in and draws nothing for
    # the others.
    fewer = copy(table)
    fewer.event_time[fewer.household .== 1] .= NaN
    @test draw(fewer) == filter(!=(1), base)
end

@testset "case-ascertained boundaries" begin
    table = DataFrame(
        household = [1, 1, 2, 2, 2, 2],
        vaccinated = [false, true, false, true, false, true],
        event_time = [0.5, 3.0, 2.0, 3.0, 13.0, NaN],
    )
    data = case_ascertained_data(
        StableRNG(1), table; arm = :vaccinated, start = 1.0, stop = 20.0,
        coprimary_window = 1.0, follow_up = 10.0
    )
    # Household 1 has its index case before `start`, so it is left out. In
    # household 2 the index case is at 2, the contact ill at 3 (the end of the
    # co-primary window) is co-primary, and the contact ill at 13 (the end of
    # follow-up) is kept as an event at `follow_up`.
    @test data.cluster == [2, 2]
    @test data.arm == ["control", "intervention"]
    @test data.event == [true, false]
    @test data.time == [10.0, 10.0]
    # An index case exactly at `start` or `stop` is kept.
    @test unique(
        case_ascertained_data(
            StableRNG(1), table; arm = :vaccinated, start = 0.5, stop = 2.0,
            follow_up = 10.0
        ).cluster
    ) == [1, 2]
end
