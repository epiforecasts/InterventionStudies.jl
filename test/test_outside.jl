using EpiBranch
using DataFrames
using Distributions
using ExplicitImports
using StableRNGs
using Statistics

# What is in testutils is evaluated in a scope with only
# `using InterventionStudies`, as a package outside it would have it.
const OUTSIDE_FILES = [
    joinpath(@__DIR__, "testutils", f) for f in (
            "outside_design.jl", "outside_simulator.jl", "outside_illness.jl", "outside_timing.jl",
            "outside_diagnostic_test.jl", "outside_case_finding.jl", "outside_estimator.jl",
            "outside_allocation_rule.jl", "outside_outcome_model.jl", "outside_score_boundary.jl",
            "outside_single_arm_rule.jl", "outside_spending.jl",
        )
]
module OutsideScope
    using InterventionStudies
    using Distributions: Beta, Normal, quantile
    using Random: randexp
    for file in Main.OUTSIDE_FILES
        include(file)
    end
end

@testset "A simulator written outside the package" begin
    hazard, end_time, efficacy = 0.01, 50.0, 0.6
    model = OutsideScope.ConstantHazard(200, 50, hazard, end_time)

    @testset "runs a design of the package" begin
        design = IndividuallyRandomised()
        study = add_design(model, design, efficacy)
        estimates = [
            estimate_effect(
                CoxHazardRatio(),
                trial_data(OutsideScope.simulate_study(StableRNG(seed), study), design; end_of_follow_up = end_time)
            ).effect
                for seed in 1:20
        ]
        @test median(estimates) ≈ efficacy atol = 0.03
    end

    @testset "runs a design written outside the package" begin
        high, low = 0.9, 0.3
        design = OutsideScope.CoverageTrial(:cluster, high, low, 0.0)
        study = add_design(model, design, efficacy)
        risk_vaccinated = 1 - exp(-hazard * (1 - efficacy) * end_time)
        risk = 1 - exp(-hazard * end_time)
        arm_risk(coverage) = coverage * risk_vaccinated + (1 - coverage) * risk
        overall, total = Float64[], Float64[]
        for seed in 1:20
            run = OutsideScope.simulate_study(StableRNG(seed), study)
            data = trial_data(run, design; end_of_follow_up = end_time)
            @test all(length(unique(g.arm)) == 1 for g in groupby(data, :cluster))
            push!(overall, estimate_effect(AttackRateRatio(), arm_counts(data; outcome = :event)).effect)
            push!(total, estimate_effect(CoxHazardRatio(), data[data.eligible, :]).effect)
        end
        @test median(overall) ≈ 1 - arm_risk(high) / arm_risk(low) atol = 0.02
        # In both arms, everyone who receives the intervention gets it at the
        # start of follow-up, so among them the arms do not differ.
        @test median(total) ≈ 0 atol = 0.05
    end

    @testset "passes the check of analysis_data" begin
        people = DataFrame(
            arm = repeat(["intervention", "control"], 50), event_time = 1.0:100.0,
            cluster = repeat(1:10, 10), eligible = true
        )
        design = OutsideScope.CoverageTrial(:cluster, 0.9, 0.3, 0.0)
        @test check_analysis_data(people, design, [10.0, 50.0]; end_of_follow_up = 80.0) === nothing
    end

    @testset "refuses an event it does not record" begin
        design = IndividuallyRandomised()
        run = OutsideScope.simulate_study(StableRNG(1), add_design(model, design, efficacy))
        @test_throws ArgumentError trial_data(run, design; event = :onset, end_of_follow_up = end_time)
        @test_throws ArgumentError arm_counts(run, design, [10.0]; event = :onset, end_of_follow_up = end_time)
    end

    @testset "refuses a unit it does not support" begin
        study = add_design(model, RingTrial(), efficacy)
        @test_throws ArgumentError OutsideScope.simulate_study(StableRNG(1), study)
    end
end

@testset "A design written outside the package runs on EpiBranch" begin
    # All-or-nothing protection of a share of each cluster: the attack rate
    # among the rest of a well-mixed cluster solves 1 - a = exp(-R0 (1 - immune) a).
    final_size(r0, immune) = (
        a = 0.5; for _ in 1:10_000
            a = 1 - exp(-r0 * (1 - immune) * a)
        end; a
    )
    r0, k, m, efficacy, high, low = 3.0, 20, 1000, 0.8, 0.6, 0.2
    outbreak = ModelSpec(
        MixingProcess(;
            population = Population(fill(m, k)), mixing_by = (:community,),
            rate = (a, b) -> a == b ? r0 / m : 0.0
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    design = OutsideScope.CoverageTrial(:community, high, low, 0.0)
    model = add_design(
        outbreak, design,
        when -> MassVaccination(; eligibility_time = when, all_or_nothing_efficacy = efficacy, leaky_efficacy = 1.0)
    )
    attack = Dict("intervention" => Float64[], "control" => Float64[])
    for seed in 1:8
        state = simulate(model; initial_cases = [c * m + i for c in 0:(k - 1) for i in 1:10], rng = StableRNG(seed))
        data = trial_data(state, design; end_of_follow_up = 1000.0)
        for cluster in groupby(data, :cluster)
            push!(attack[first(cluster.arm)], mean(cluster.event))
        end
    end
    overall(coverage) = (1 - coverage * efficacy) * final_size(r0, coverage * efficacy)
    @test median(attack["intervention"]) ≈ overall(high) atol = 0.02
    @test median(attack["control"]) ≈ overall(low) atol = 0.02
end

@testset "the other kinds of component written outside the package" begin
    @testset "illness, timing and diagnostic test in a test-negative study" begin
        n = 20_000
        table = DataFrame(
            vaccinated = iseven.(1:n), event_time = fill(NaN, n), recovery_time = fill(NaN, n)
        )
        illness = OutsideScope.VaccineSensitiveIllness(0.04, 0.01)
        timing = OutsideScope.FirstTestOnly(DailyTesting())
        data = test_negative_data(StableRNG(1), table; stop = 50.0, other_illness = illness, testing = timing)
        @test allunique(data.person)
        @test !any(data.test_positive)
        tested(v) = count(data.vaccinated .== v) / count(table.vaccinated .== v)
        @test tested(true) ≈ 1 - exp(-0.01 * 50) atol = 0.02
        @test tested(false) ≈ 1 - exp(-0.04 * 50) atol = 0.02

        infected = DataFrame(
            vaccinated = falses(5000), event_time = fill(10.0, 5000), recovery_time = fill(15.0, 5000)
        )
        data = test_negative_data(
            StableRNG(2), infected; stop = 50.0, other_illness = OutsideScope.VaccineSensitiveIllness(0.0, 0.0),
            testing = timing, test = OutsideScope.ImperfectTest(0.7)
        )
        @test nrow(data) == 5000
        @test mean(data.test_positive) ≈ 0.7 atol = 0.03
        @test_throws ArgumentError test_negative_data(
            StableRNG(2), select(infected, Not(:recovery_time)); stop = 50.0, other_illness = illness, testing = timing
        )
    end

    @testset "a way of finding cases" begin
        data = DataFrame(
            arm = ["control", "control", "intervention", "intervention"], cluster = [1, 1, 2, 2],
            time = [3.0, 10.0, 1.0, 10.0], event = [true, false, true, false],
        )
        method = OutsideScope.EndOfFollowUpSerology()
        found = find_cases(StableRNG(1), data, method)
        @test found.event == data.event
        @test found.visits == zeros(Int, 4)
        @test study_cost(found, method; enrolment_cost = 360, visit_cost = 120) == 2 * (360 + 120)
    end

    @testset "an estimator and its pooling" begin
        counts(cases_i, n_i, cases_c, n_c) = DataFrame(
            arm = [fill("intervention", n_i); fill("control", n_c)],
            event = [1:n_i .<= cases_i; 1:n_c .<= cases_c], time = 1.0,
        )
        estimator = OutsideScope.SmoothedRiskRatio()
        data = counts(10, 100, 25, 100)
        a, b = 10.5, 25.5
        log_ratio = log(a / 101) - log(b / 101)
        se = sqrt(1 / a - 1 / 101 + 1 / b - 1 / 101)
        @test InterventionStudies.log_ratio_se(estimator, data) == (log_ratio, se)
        @test estimate_effect(estimator, data).effect ≈ 1 - exp(log_ratio)
        @test isfinite(estimate_effect(estimator, counts(0, 100, 25, 100)).effect)
        strata = vcat(
            insertcols(data, :stratum => 1), insertcols(counts(30, 200, 50, 150), :stratum => 2)
        )
        pooled = estimate_effect(InverseVarianceMeta(estimator; strata = :stratum), strata)
        parts = [InterventionStudies.log_ratio_se(estimator, strata[strata.stratum .== s, :]) for s in 1:2]
        weights = [1 / p[2]^2 for p in parts]
        @test pooled.effect ≈ 1 - exp(sum(weights .* first.(parts)) / sum(weights))
    end

    @testset "an allocation rule and an outcome model" begin
        better = (
            cases = (intervention = 2, control = 30), participants = (intervention = 100, control = 100),
            person_time = (intervention = 1000.0, control = 1000.0), day = 30,
        )
        rule = OutsideScope.ChaseTheLeader(0.8)
        @test InterventionStudies.allocation_probability(rule, StableRNG(1), better) == 0.8

        outbreak = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
            progression = [
                Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
            ]
        )
        vaccine(when) = MassVaccination(; eligibility_time = when, leaky_efficacy = 1.0)
        design = AdaptiveTrial(; rule, enrolment_rate = 30, enrolment_end = 30)
        run = simulate_trial(StableRNG(3), outbreak, design, vaccine; end_of_follow_up = 100, n_initial = 10)
        @test all(p -> p in (0.5, 0.8), run.allocation)
        @test first(run.allocation) == 0.5
        @test nrow(run.data) > 0

        outcome = OutsideScope.JeffreysBinary()
        @test probability_of_superiority(StableRNG(1), better; outcome) > 0.99
        @test probability_of_superiority(StableRNG(1), better; outcome, draws = 100_000) ≈
            probability_of_superiority(StableRNG(1), better; outcome = BinaryOutcome(), draws = 100_000) atol = 0.01
        thompson = ThompsonAllocation(; outcome, bounds = (0.1, 0.9))
        @test InterventionStudies.allocation_probability(thompson, StableRNG(1), better) > 0.5
    end

    @testset "stopping rules and a spending function" begin
        critical = quantile(Normal(), 0.975)
        boundary = OutsideScope.ConstantZBoundary(critical)
        v = [0.25, 0.5, 0.75, 1.0]
        @test monitor(boundary, [0.1, 0.2, 3.0, 0.0], v) == (look = 3, conclusion = :upper)
        @test monitor(boundary, [0.1, 0.2, 0.3, 0.2], v) == (look = 4, conclusion = :continue)
        distribution = stopping_distribution(boundary, v)
        @test sum(distribution.probability) ≈ 1
        @test 1 - only(distribution.probability[distribution.conclusion .== :continue]) ≈
            crossing_probability(fill(critical, 4), v) atol = 1.0e-3

        rule = OutsideScope.FirstSuccesses(3, 10)
        p = 0.3
        stopping = stopping_distribution(rule, p)
        @test sum(stopping.probability) ≈ 1
        @test only(stopping.probability[(stopping.n .== 3) .& (stopping.conclusion .== :success)]) ≈ p^3
        @test monitor(rule, [false, true, true, true]) == (n = 4, conclusion = :success)

        spending = OutsideScope.LinearSpending()
        bounds = sequential_boundaries([0.5, 1.0]; spending)
        @test only(sequential_boundaries([1.0]; spending)) ≈ critical atol = 1.0e-6
        @test 2 * (1 - cdf(Normal(), bounds[1])) ≈ 0.05 / 2 atol = 1.0e-4
        @test crossing_probability(bounds, [0.5, 1.0]) ≈ 0.05 atol = 1.0e-4
    end
end

@testset "outside code reaches InterventionStudies only through public names" begin
    for file in OUTSIDE_FILES
        @test check_all_explicit_imports_are_public(OutsideScope, file) === nothing
        @test check_all_qualified_accesses_are_public(OutsideScope, file) === nothing
    end
end
