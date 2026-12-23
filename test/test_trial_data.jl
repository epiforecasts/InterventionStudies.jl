using DataFrames
using StableRNGs

@testset "IndividuallyRandomised" begin
    d = IndividuallyRandomised()
    @test d.allocation == 0.5 && d.intervention_time == 0 && d.control_intervention_time == Inf
    @test_throws ArgumentError IndividuallyRandomised(allocation = 1.0)
    @test_throws ArgumentError IndividuallyRandomised(intervention_time = 5, control_intervention_time = 5)
end

@testset "trial_data by hand" begin
    table = DataFrame(
        arm = ["intervention", "control", "control", "intervention", "other", missing, "control"],
        event_time = [3.0, 12.0, NaN, 0.5, 2.0, 2.0, missing],
        index = [false, false, false, false, false, false, true],
    )
    design = IndividuallyRandomised()
    data = trial_data(table, design; count_from = 1.0, end_of_follow_up = 10.0, exclude = :index)
    # The vaccine case at 0.5 is before follow-up starts, the "other" and
    # missing arms and the index case are left out.
    @test data.arm == ["intervention", "control", "control"]
    @test data.time == [2.0, 9.0, 9.0]
    @test data.event == [true, false, false]

    # Events at the start and at the end of follow-up.
    edges = DataFrame(arm = ["intervention", "control", "control"], event_time = [1.0, 10.0, 10.5])
    data = trial_data(edges, design; count_from = 1.0, end_of_follow_up = 10.0)
    @test data.time == [0.0, 9.0, 9.0]
    @test data.event == [true, true, false]

    deferred = IndividuallyRandomised(control_intervention_time = 8.0)
    data = trial_data(table, deferred; end_of_follow_up = 10.0, exclude = :index)
    @test data.time == [3.0, 8.0, 8.0, 0.5]
    @test data.event == [true, false, false, true]

    @test_throws ArgumentError trial_data(table, design)
    @test_throws ArgumentError trial_data(table, design; end_of_follow_up = 1.0, count_from = 2.0)
    @test_throws ArgumentError trial_data(table, design; end_of_follow_up = 1.0, count_from = -1.0)
end

@testset "trial_data keeps further columns" begin
    table = DataFrame(
        arm = ["intervention", "control", "control", "intervention"],
        event_time = [3.0, NaN, 1.0, 6.0], community = [1, 2, 2, 1],
        symptomatic = [true, missing, false, true],
    )
    data = trial_data(table, IndividuallyRandomised(); end_of_follow_up = 10.0, columns = (:community, :symptomatic))
    @test data.community == [1, 2, 2, 1]
    @test isequal(data.symptomatic, [true, missing, false, true])
    @test estimate_effect(CoxHazardRatio(strata = :community), data).effect isa Float64
    table.cluster = table.community
    table.eligible = fill(true, 4)
    clustered = trial_data(table, ClusterRandomised(); end_of_follow_up = 10.0, columns = (:symptomatic,))
    @test names(clustered) == ["arm", "time", "event", "cluster", "eligible", "symptomatic"]

    # A further column cannot replace one the analysis data compute.
    table.time = fill(100.0, 4)
    table.event = fill(false, 4)
    for name in (:arm, :time, :event)
        @test_throws ArgumentError trial_data(table, IndividuallyRandomised(); end_of_follow_up = 10.0, columns = (name,))
    end
    @test_throws ArgumentError trial_data(table, ClusterRandomised(); end_of_follow_up = 10.0, columns = (:cluster,))
end

@testset "trial_data for a ring trial" begin
    table = DataFrame(
        arm = ["intervention", "intervention", "control", "control", "control"],
        cluster = [1, 1, 2, 2, 2], enrolment_time = [5.0, 5.0, 30.0, 30.0, 30.0],
        event_time = [12.0, 30.0, 45.0, 35.0, NaN],
    )
    design = RingTrial()
    data = trial_data(table, design; count_from = 10.0, count_until = 30.0)
    # Ring 1 is followed from day 15 to day 35 and ring 2 from day 40 to day
    # 60, so the cases on days 12 and 35 came before follow-up.
    @test data.cluster == [1, 2, 2]
    @test data.event == [true, true, false]
    @test data.time == [15.0, 5.0, 20.0]
    @test_throws UndefKeywordError trial_data(table, design)
    @test_throws ArgumentError trial_data(table, design; count_until = Inf)
    @test_throws ArgumentError RingTrial(control_intervention_delay = 0.0)

    table.gone = [false, false, true, false, false]
    left = trial_data(table, design; count_from = 10.0, count_until = 30.0, exclude = :gone)
    @test left.cluster == [1, 2]
    @test left.event == [true, false]

    table.site = ["a", "a", "b", "b", "b"]
    kept = trial_data(table, design; count_from = 10.0, count_until = 30.0, columns = (:site,))
    @test kept.site == ["a", "b", "b"]
    @test_throws ArgumentError trial_data(table, design; count_from = 10.0, count_until = 30.0, columns = (:cluster,))
end

@testset "permutation_test on a ring trial" begin
    rings = repeat(1:6; inner = 10)
    table = DataFrame(
        arm = [r <= 3 ? "intervention" : "control" for r in rings],
        group = rings, enrolment_time = 0.0,
        event_time = [r >= 4 && i % 10 < 4 ? 20.0 : NaN for (i, r) in enumerate(rings)],
    )
    r = permutation_test(
        StableRNG(1), table, RingTrial(), AttackRateRatio();
        allocation = :arm, cluster = :group, count_until = 40.0, n_permutations = 99
    )
    @test r.z == Inf
    @test 0.0 < r.p_value < 0.3
    renamed = rename(table, :group => :cluster)
    r2 = permutation_test(
        StableRNG(1), renamed, RingTrial(), AttackRateRatio();
        allocation = :arm, count_until = 40.0, n_permutations = 99
    )
    @test r2 == r
    @test trial_data(table, RingTrial(); cluster = :group, count_until = 40.0).cluster == rings
end

@testset "IndividuallyRandomised draws the arm before enrolment" begin
    full, partial = IndividuallyRandomised(), IndividuallyRandomised(participation = 0.5)
    for seed in 1:50
        a = InterventionStudies.assign(full, StableRNG(seed))
        b = InterventionStudies.assign(partial, StableRNG(seed))
        @test b.arm === :not_enrolled || b == a
    end
end

@testset "permutation_test names an allocation column the analysis does not read" begin
    cluster = repeat(1:8; inner = 25)
    parallel = DataFrame(;
        cluster, eligible = true,
        arm = [c <= 4 ? "intervention" : "control" for c in cluster],
        intervention_time = [c <= 4 ? 0.0 : Inf for c in cluster],
        event_time = [i % 25 < (cluster[i] <= 4 ? 3 : 12) ? 5.0 : NaN for i in 1:200],
    )
    err = try
        permutation_test(
            StableRNG(1), parallel, ClusterRandomised(), AttackRateRatio();
            allocation = :intervention_time, end_of_follow_up = 10.0, n_permutations = 19
        )
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("intervention_time", sprint(showerror, err))
    @test permutation_test(
        StableRNG(1), parallel, ClusterRandomised(), AttackRateRatio();
        allocation = :arm, end_of_follow_up = 10.0, n_permutations = 19
    ).p_value < 0.5

    wedge = DataFrame(;
        cluster, eligible = true,
        arm = [c <= 4 ? "intervention" : "control" for c in cluster],
        intervention_time = [10.0 * (1 + (c - 1) % 4) for c in cluster],
        event_time = [i % 25 < 5 ? 15.0 : NaN for i in 1:200],
    )
    @test_throws r"shuffling arm" permutation_test(
        StableRNG(1), wedge, SteppedWedge(steps = 4, first_step = 10.0, step_length = 10.0), AttackRateRatio();
        allocation = :arm, end_of_follow_up = 30.0, n_permutations = 19
    )
end
