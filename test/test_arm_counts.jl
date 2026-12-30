using DataFrames
using Random
using StableRNGs

@testset "arm_counts" begin
    df = DataFrame(
        arm = ["intervention", "intervention", "control", "control", "control", missing, "other"],
        event = [true, false, true, true, false, true, true],
        index = [missing, false, true, false, missing, false, false]
    )
    @test arm_counts(df) == ArmCounts(1, 2, 2, 3)
    @test arm_counts(df; exclude = :index) == ArmCounts(1, 2, 1, 2)

    flagged = DataFrame(
        arm = ["intervention", "intervention", "control", "control"],
        event = [true, false, true, true], flag = [0, 1, 0, missing]
    )
    @test arm_counts(flagged; exclude = :flag) == ArmCounts(1, 1, 2, 2)
    flagged.flag = [0, 2, 0, 0]
    err = try
        arm_counts(flagged; exclude = :flag)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("flag", err.msg)

    symbols = DataFrame(group = [:a, :b, :b], case = [true, true, false])
    @test arm_counts(symbols; arm = :group, outcome = :case, intervention = :a, control = "b") ==
        ArmCounts(1, 1, 1, 2)

    data = trial_data(
        DataFrame(arm = ["intervention", "control", "control"], event_time = [1.0, 2.0, NaN]),
        IndividuallyRandomised(); end_of_follow_up = 10.0
    )
    @test arm_counts(data) == ArmCounts(1, 1, 1, 2)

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
    # Events at the start of follow-up in the second design.
    table.arm[4:5] .= ["intervention", "control"]
    table.event_time[4:5] .= 10.0
    table.excluded[4:5] .= false
    reference(design; kwargs...) = [
        arm_counts(trial_data(table, design; analysis_time = t, kwargs...))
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
            (SteppedWedge(steps = 3, step_length = 10.0), (; end_of_follow_up = 55.0, exclude = :excluded)),
        )
        @test arm_counts(table, design, times; kwargs...) == reference(design; kwargs...)
    end
    @test arm_counts(table, IndividuallyRandomised(), Float64[]; end_of_follow_up = 50.0) == ArmCounts[]
    @test_throws ArgumentError arm_counts(table, IndividuallyRandomised(), times; count_from = -1.0)
    @test_throws ArgumentError arm_counts(table, IndividuallyRandomised(), times)
end

struct ToyDesign <: InterventionStudies.AbstractDesign end
struct ToySimulation end

function InterventionStudies.analysis_data(table, ::ToyDesign; analysis_time = Inf)
    all(.!table.index) || error("index cases reached the design")
    seen = table.time .<= analysis_time
    return DataFrame(arm = table.arm[seen], event = table.event[seen])
end

function InterventionStudies.person_table(::ToySimulation, ::ToyDesign; event = :infection, columns = ())
    return DataFrame(
        arm = ["intervention", "control", "control", "intervention"],
        time = [1.0, 2.0, 3.0, 4.0], event = [true, false, true, true],
        index = [false, false, false, true]
    )
end

@testset "arm_counts at many times for other designs, simulations and invalid input" begin
    times = [0.0, 2.0, 5.0]
    expected = [ArmCounts(0, 0, 0, 0), ArmCounts(1, 1, 0, 1), ArmCounts(1, 1, 1, 2)]
    @test arm_counts(ToySimulation(), ToyDesign(), times) == expected
    @test trial_data(ToySimulation(), ToyDesign()).arm == ["intervention", "control", "control"]

    rng = Xoshiro(5)
    n = 60
    table = DataFrame(
        arm = rand(rng, ["intervention", "control", missing], n),
        event_time = rand(rng, [missing, NaN, 3.0, 8.0, 12.0], n),
        cluster = rand(rng, 1:4, n), eligible = true,
        enrolment_time = round.(5 .* rand(rng, n); digits = 1),
        intervention_time = rand(rng, [2.0, 6.0], n),
        label = string.(1:n)
    )
    times = [0.0, 4.0, 9.0, Inf]
    for (design, kwargs) in (
            (IndividuallyRandomised(), (; end_of_follow_up = 20.0, columns = (:label,))),
            (RingTrial(), (; count_until = 15.0, columns = (:label,))),
            (SteppedWedge(steps = 2, step_length = 5.0), (; end_of_follow_up = 20.0, columns = (:label,))),
        )
        reference = [
            arm_counts(trial_data(table, design; analysis_time = t, kwargs...))
                for t in times
        ]
        @test arm_counts(table, design, times; kwargs...) == reference
    end

    sw = SteppedWedge(steps = 2, step_length = 5.0)
    @test_throws ArgumentError arm_counts(table, sw, times; end_of_follow_up = 20.0, count_from = -1.0)
    @test_throws ArgumentError arm_counts(table, sw, times; end_of_follow_up = 0.0)
    @test_throws ArgumentError arm_counts(table, RingTrial(), times; count_from = -1.0, count_until = 5.0)
    @test_throws ArgumentError arm_counts(table, RingTrial(), times; count_until = 5.0, count_from = 6.0)
    @test_throws UndefKeywordError arm_counts(table, RingTrial(), times)
    @test_throws ArgumentError arm_counts(table, RingTrial(), times; count_until = Inf)
end

@testset "yes/no columns of 0 and 1" begin
    as_int(x) = Int.(x)
    data = DataFrame(
        arm = repeat(["intervention", "control"]; inner = 50), time = repeat(1.0:50.0, 2),
        event = [i <= 50 ? i <= 5 : i <= 70 for i in 1:100]
    )
    coded = transform(data, :event => as_int => :event)
    @test arm_counts(coded) == arm_counts(data) == ArmCounts(5, 50, 20, 50)
    for est in (AttackRateRatio(), IncidenceRateRatio(), CoxHazardRatio())
        @test estimate_effect(est, coded) == estimate_effect(est, data)
    end

    people = DataFrame(vaccinated = [true, false, true, false], event_time = [1.0, 2.0, 3.0, NaN])
    coded_people = DataFrame(vaccinated = [1, 0, 1, 0], event_time = people.event_time)
    tests = test_negative_data(StableRNG(1), people; stop = 10.0, other_illness = 1.0)
    @test test_negative_data(StableRNG(1), coded_people; stop = 10.0, other_illness = 1.0) == tests
    @test any(tests.vaccinated)
    cohort = cohort_data(people, tests; stop = 10.0)
    coded_tests = transform(tests, :test_positive => as_int => :test_positive)
    @test cohort_data(coded_people, coded_tests; stop = 10.0) == cohort

    cases = DataFrame(
        arm = ["intervention", "control", "control"], time = [3.0, 3.0, 7.0],
        event = [true, true, true], symptomatic = [true, false, true]
    )
    @test serology_data(
        transform(cases, :symptomatic => as_int => :symptomatic), [10.0, 5.0]
    ) == serology_data(cases, [10.0, 5.0])

    households = DataFrame(
        household = [1, 1, 1, 1], event_time = [1.0, NaN, 2.0, NaN],
        arm = [true, true, false, false]
    )
    followed = case_ascertained_data(StableRNG(1), households; follow_up = 10.0)
    @test nrow(followed) == 3
    @test case_ascertained_data(
        StableRNG(1), transform(households, :arm => as_int => :arm); follow_up = 10.0
    ) == followed

    for bad in (missing, 2, "yes")
        @test_throws "event" arm_counts(DataFrame(arm = ["control"], event = [bad]))
    end
    @test_throws "vaccinated" test_negative_data(
        StableRNG(1), DataFrame(vaccinated = [missing, 1], event_time = [1.0, 2.0]);
        stop = 10.0, other_illness = 1.0
    )
    @test_throws "test_positive" cohort_data(
        people, DataFrame(person = [1], time = [1.0], test_positive = [missing]); stop = 10.0
    )
    @test_throws "symptomatic" serology_data(
        DataFrame(arm = ["control"], time = [3.0], event = [true], symptomatic = [missing]), [10.0]
    )
    @test_throws "event" estimate_effect(
        CoxHazardRatio(), DataFrame(arm = ["control", "intervention"], time = [1.0, 2.0], event = [missing, 1])
    )
    @test_throws "event" estimate_effect(
        IncidenceRateRatio(), DataFrame(arm = ["control", "intervention"], time = [1.0, 2.0], event = [missing, 1])
    )
end

@testset "_yes_no" begin
    yes_no = InterventionStudies._yes_no
    @test yes_no(true, :x) === true
    @test yes_no(false, :x) === false
    @test [yes_no(v, :x) for v in (0, 1, 0.0, 1.0, 0x01)] == [false, true, false, true, true]
    for bad in (missing, 2, 0.5, -1, "1", nothing)
        err = try
            yes_no(bad, :flag)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("`flag`", err.msg)
        @test occursin(repr(bad), err.msg)
    end
    @test_throws "event" serology_data(
        DataFrame(arm = ["control"], time = [3.0], event = [missing], symptomatic = [false]), [10.0]
    )
end
