using Random
using DataFrames

@testset "SteppedWedge trial_data by hand" begin
    design = SteppedWedge(steps = 3, first_step = 10.0, step_length = 10.0)
    @test crossover_time(design, 3) == 30.0
    @test_throws ArgumentError SteppedWedge(steps = 0, step_length = 1.0)
    table = DataFrame(
        cluster = [1, 1, 2, 2],
        intervention_time = [10.0, 10.0, 30.0, 30.0],
        event_time = [5.0, 25.0, 12.0, NaN],
    )
    data = trial_data(table, design; count_from = 5.0, end_of_follow_up = 40.0)
    # Person 1: case at 5, before crossover. Person 2: control until 10, then
    # vaccine from 15, case at 25. Person 3: case at 12, before crossover at 30.
    # Person 4: control until 30, vaccine from 35 to 40.
    @test data.arm == ["control", "control", "intervention", "control", "control", "intervention"]
    @test data.entry == [0.0, 0.0, 15.0, 0.0, 0.0, 35.0]
    @test data.time == [5.0, 10.0, 25.0, 12.0, 30.0, 40.0]
    @test data.event == [true, false, true, true, false, false]
    @test data.cluster == [1, 1, 1, 2, 2, 2]

    # A further column is repeated on both rows of a person.
    table.age = [30, 40, 50, 60]
    kept = trial_data(table, design; count_from = 5.0, end_of_follow_up = 40.0, columns = (:age,))
    @test kept.age == [30, 40, 40, 50, 60, 60]
    table.entry = fill(100.0, 4)
    @test_throws ArgumentError trial_data(table, design; end_of_follow_up = 40.0, columns = (:entry,))

    # A case while the vaccine takes effect counts in neither arm.
    early = DataFrame(cluster = [1], intervention_time = [10.0], event_time = [12.0])
    data = trial_data(early, design; count_from = 5.0, end_of_follow_up = 40.0)
    @test data.arm == ["control"] && data.event == [false]
end

@testset "SteppedWedge analysis on calendar time" begin
    design = SteppedWedge(steps = 4, first_step = 5.0, step_length = 5.0)
    rng = Random.Xoshiro(1)
    n = 400
    table = DataFrame(
        cluster = repeat(1:40, inner = 10),
        intervention_time = repeat([crossover_time(design, 1 + (c % 4)) for c in 1:40], inner = 10),
        event_time = [rand(rng) < 0.6 ? 40 * rand(rng) : NaN for _ in 1:n],
    )
    data = trial_data(table, design; end_of_follow_up = 40.0)
    @test isfinite(estimate_effect(CoxHazardRatio(entry = :entry), data).effect)
    # Within a cluster everyone at risk on calendar time is in one arm, so the
    # stratified partial likelihood carries no information on the effect.
    stratified = estimate_effect(CoxHazardRatio(entry = :entry, strata = :cluster), data)
    @test !isfinite(stratified.effect)
end
