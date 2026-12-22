using DataFrames
using Distributions
using Random
using StableRNGs
using Statistics

# A two-arm trial in which everyone is followed from time 0 and becomes a case
# at a constant hazard, lower in the intervention arm by `effect`.
function constant_hazard_trial(rng, n, hazard, effect)
    arm = ifelse.(rand(rng, n) .< 0.5, "intervention", "control")
    rate = ifelse.(arm .== "intervention", hazard * (1 - effect), hazard)
    return DataFrame(arm = arm, event_time = rand.(rng, Exponential.(1 ./ rate)))
end

@testset "group-sequential monitoring of simulated trials" begin
    design = IndividuallyRandomised()
    times = [10.0, 20.0, 30.0, 40.0]
    hazard = 0.004
    # About 270 cases by time 40 with no effect.
    monitor(table; kwargs...) = group_sequential(
        table, design, CoxHazardRatio(); analysis_times = times,
        planned_events = 270, end_of_follow_up = 40.0, grid = 201, kwargs...
    )
    rng = StableRNG(21)
    reps = 1500
    null = [monitor(constant_hazard_trial(rng, 2000, hazard, 0.0)) for _ in 1:reps]
    @test mean(r.rejected for r in null) ≈ 0.05 atol = 0.017
    # Testing at the 5% level at every analysis rejects far more often.
    naive = mean(any(abs.(r.looks.z) .>= 1.959963984540054) for r in null if r.look == 4)
    @test naive > 0.08

    # With an effect, most trials stop early, and the power is close to that
    # of a single analysis at the end.
    effective = [monitor(constant_hazard_trial(rng, 2000, hazard, 0.4)) for _ in 1:300]
    @test mean(r.rejected for r in effective) > 0.85
    @test mean(r.look < 4 for r in effective) > 0.5
    @test all(r.estimate.effect > 0 for r in effective if r.rejected)

    @test_throws ArgumentError monitor(DataFrame(arm = String[], event_time = Float64[]); analysis_times = [20.0, 10.0])
    @test_throws ArgumentError monitor(DataFrame(arm = String[], event_time = Float64[]); planned_events = 0)
end

@testset "interim analysis data" begin
    table = DataFrame(
        arm = ["intervention", "control", "control", "intervention"],
        event_time = [5.0, 15.0, NaN, 25.0],
    )
    data = trial_data(table, IndividuallyRandomised(); end_of_follow_up = 30.0, analysis_time = 20.0)
    @test data.event == [true, true, false, false]
    @test data.time == [5.0, 15.0, 20.0, 20.0]
    @test nrow(trial_data(table, IndividuallyRandomised(); end_of_follow_up = 30.0, analysis_time = 0.0)) == 0

    rings = DataFrame(
        arm = ["intervention", "control", "control"], cluster = [1, 2, 2],
        enrolment_time = [0.0, 8.0, 8.0], event_time = [12.0, 19.0, NaN],
    )
    data = trial_data(rings, RingTrial(); count_from = 2.0, count_until = 20.0, analysis_time = 15.0)
    @test data.cluster == [1, 2, 2]
    @test data.event == [true, false, false]
    @test data.time == [10.0, 5.0, 5.0]
    # A ring whose follow-up has not started by the analysis is left out.
    @test trial_data(rings, RingTrial(); count_from = 2.0, count_until = 20.0, analysis_time = 9.0).cluster == [1]
end

@testset "looks held by group_sequential" begin
    table = DataFrame(
        arm = ["intervention", "control", "control", "control", "intervention", "control"],
        event_time = [1.0, 2.0, 3.0, 15.0, 25.0, 26.0],
    )
    monitor(; kwargs...) = group_sequential(
        table, IndividuallyRandomised(), CoxHazardRatio();
        analysis_times = [5.0, 10.0, 20.0, 30.0], end_of_follow_up = 30.0, kwargs...
    )
    # The analysis at 10 adds no case and is skipped.
    looks = monitor(planned_events = 6).looks
    @test looks.time == [5.0, 20.0, 30.0]
    @test looks.events == [3, 4, 6]
    @test looks.information == [0.5, 4 / 6, 1.0]
    # Later looks leave the earlier boundaries unchanged.
    @test looks.boundary ≈ sequential_boundaries(looks.information)

    # The first analysis with planned_events cases is the last look, with information 1.
    result = monitor(planned_events = 4)
    @test result.looks.time == [5.0, 20.0]
    @test result.looks.events == [3, 4]
    @test result.looks.information == [0.75, 1.0]
    @test result.look == 2
    @test result.time == 20.0
    @test result.looks.boundary[2] ≈ last(sequential_boundaries([0.75, 1.0]))

    # Interim information just below one is not capped.
    @test monitor(planned_events = 4.04).looks.information == [3 / 4.04, 4 / 4.04, 1.0]
end

@testset "test statistic of each estimator" begin
    statistic = InterventionStudies.test_statistic
    arm = repeat(["intervention", "control"]; inner = 200)
    people = DataFrame(; arm, event_time = [fill(NaN, 200); fill(1.0, 40); fill(NaN, 160)])
    run(estimator; kwargs...) = group_sequential(
        people, IndividuallyRandomised(), estimator; analysis_times = [5.0],
        planned_events = 40, end_of_follow_up = 5.0, kwargs...
    )

    # No cases in one arm: the score statistic is finite and the trial stops.
    result = run(ScoreAttackRateRatio())
    @test result.rejected
    @test isfinite(only(result.looks.z)) && only(result.looks.z) < -5
    @test_throws ArgumentError run(AttackRateRatio())
    err = try
        run(AttackRateRatio())
    catch e
        e
    end
    @test occursin("ScoreAttackRateRatio", err.msg)

    # The default is the log ratio over its standard error.
    table = DataFrame(
        arm = repeat(["intervention", "control"]; inner = 100),
        event = [fill(true, 10); fill(false, 90); fill(true, 25); fill(false, 75)]
    )
    log_ratio, se = InterventionStudies.log_ratio_se(AttackRateRatio(), table)
    @test statistic(AttackRateRatio(), table) ≈ log_ratio / se
    # No cases at all gives NaN, not an error.
    @test isnan(statistic(AttackRateRatio(), DataFrame(arm = table.arm, event = falses(200))))

    # The score statistic is the signed square root of the Pearson statistic.
    @test statistic(ScoreAttackRateRatio(), table) ≈ -sqrt(
        200 * (10 * 75 - 90 * 25)^2 / (35 * 165 * 100 * 100)
    )
    @test statistic(ScoreAttackRateRatio(), DataFrame(arm = table.arm, event = reverse(table.event))) > 0

    # ClusterRiskRatio: the normal quantile with the p-value of the t statistic.
    clusters = DataFrame(
        arm = repeat(["intervention", "control"]; inner = 30), cluster = repeat(1:6; inner = 10),
        event = [i <= n for n in (1, 2, 3, 5, 6, 7) for i in 1:10]
    )
    lr, s = InterventionStudies.log_ratio_se(ClusterRiskRatio(), clusters)
    p = 2 * ccdf(TDist(4), abs(lr / s))
    @test statistic(ClusterRiskRatio(), clusters) ≈ -quantile(Normal(), 1 - p / 2)
    @test abs(statistic(ClusterRiskRatio(), clusters)) < abs(lr / s)
end

@testset "type I error of ClusterRiskRatio with few clusters" begin
    rng = StableRNG(5)
    reps = 4000
    rejected = 0
    for _ in 1:reps
        # Three clusters per arm, risks varying between clusters, no effect.
        risks = rand(rng, Beta(4, 8), 6)
        data = DataFrame(
            arm = repeat(["intervention", "control"]; inner = 150),
            cluster = repeat(1:6; inner = 50),
            event = [rand(rng) < risks[c] for c in 1:6 for _ in 1:50]
        )
        z = InterventionStudies.test_statistic(ClusterRiskRatio(), data)
        rejected += abs(z) >= 1.959963984540054
    end
    @test rejected / reps ≈ 0.05 atol = 0.012
end
