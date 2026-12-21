using EpiBranch
using DataFrames
using Distributions
using ExplicitImports
using StableRNGs
using Statistics

# The design and the simulator in testutils are evaluated in a scope with only
# `using InterventionStudies`, as a package outside it would have them.
const OUTSIDE_FILES = [joinpath(@__DIR__, "testutils", f) for f in ("outside_design.jl", "outside_simulator.jl")]
module OutsideScope
    using InterventionStudies
    using Random: randexp
    include(joinpath(@__DIR__, "testutils", "outside_design.jl"))
    include(joinpath(@__DIR__, "testutils", "outside_simulator.jl"))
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

@testset "outside code reaches InterventionStudies only through public names" begin
    for file in OUTSIDE_FILES
        @test check_all_explicit_imports_are_public(OutsideScope, file) === nothing
        @test check_all_qualified_accesses_are_public(OutsideScope, file) === nothing
    end
end
