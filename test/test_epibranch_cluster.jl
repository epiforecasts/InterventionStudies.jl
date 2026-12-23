using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

# Final size within one well-mixed cluster in which a share `immune` of people
# cannot be infected: the attack rate among the rest solves 1 - a = exp(-R0 (1 - immune) a).
function cluster_final_size(r0, immune)
    a = 0.5
    for _ in 1:10_000
        a = 1 - exp(-r0 * (1 - immune) * a)
    end
    return a
end

@testset "EpiBranch cluster-randomised trial against final size" begin
    r0, k, m, coverage, efficacy = 3.0, 20, 1000, 0.6, 0.8
    outbreak = ModelSpec(
        MixingProcess(;
            population = Population(fill(m, k)), mixing_by = (:community,),
            rate = (a, b) -> a == b ? r0 / m : 0.0
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    design = ClusterRandomised(; coverage)
    # People are numbered by community, so ten cases start each outbreak.
    seeds = [c * m + i for c in 0:(k - 1) for i in 1:10]
    model = add_design(outbreak, design, when -> MassVaccination(; eligibility_time = when, all_or_nothing_efficacy = efficacy, leaky_efficacy = 1.0))

    effects = Dict(e => Float64[] for e in (:overall, :total, :indirect, :direct))
    for seed in 1:12
        state = simulate(model; initial_cases = seeds, rng = StableRNG(seed))
        data = trial_data(state, design; end_of_follow_up = 1000.0)
        @test all(length(unique(g.arm)) == 1 for g in groupby(data, :cluster))
        risk_ratio(d) = estimate_effect(AttackRateRatio(), arm_counts(d)).effect
        push!(effects[:overall], risk_ratio(data))
        push!(effects[:total], risk_ratio(data[data.eligible, :]))
        push!(effects[:indirect], risk_ratio(data[.!data.eligible, :]))
        intervention_clusters = data[data.arm .== "intervention", :]
        intervention_clusters.arm = ifelse.(intervention_clusters.eligible, "intervention", "control")
        push!(effects[:direct], risk_ratio(intervention_clusters))
    end
    a_control = cluster_final_size(r0, 0.0)
    a_vaccine = cluster_final_size(r0, coverage * efficacy)
    @test median(effects[:overall]) ≈ 1 - (1 - coverage * efficacy) * a_vaccine / a_control atol = 0.03
    @test median(effects[:total]) ≈ 1 - (1 - efficacy) * a_vaccine / a_control atol = 0.03
    @test median(effects[:indirect]) ≈ 1 - a_vaccine / a_control atol = 0.03
    @test median(effects[:direct]) ≈ efficacy atol = 0.03
end

# Isolation at onset in the intervention clusters only, through an EpiBranch
# eligibility rule that reads the arm assigned by the design.
struct InInterventionArm <: EpiBranch.IsolationEligibility end
EpiBranch.is_eligible_for_isolation(::InInterventionArm, ind, state) =
    ind.state[:arm] === :intervention

@testset "EpiBranch cluster-randomised trial of isolation" begin
    # Onset and recovery race from infection at rates `onset` and 1, so with
    # isolation at onset a case transmits for a mean of 1 / (1 + onset) and the
    # reproduction number in intervention clusters is r0 / (1 + onset).
    r0, k, m, onset = 3.0, 20, 1000, 1.0
    outbreak = ModelSpec(
        MixingProcess(;
            population = Population(fill(m, k)), mixing_by = (:community,),
            rate = (a, b) -> a == b ? r0 / m : 0.0
        );
        progression = [
            Transition(:onset; from = :infection, delay = Exponential(1 / onset)),
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    design = ClusterRandomised()
    isolation = Isolation(; delay = 0.0, duration = Inf, eligibility = InInterventionArm())
    model = add_design(outbreak, design, isolation)
    seeds = [c * m + i for c in 0:(k - 1) for i in 1:10]

    # Ten index cases can still die out by chance in an intervention cluster,
    # so the median attack rate per cluster is compared with the final size.
    attack = Dict("intervention" => Float64[], "control" => Float64[])
    for seed in 1:12
        state = simulate(model; initial_cases = seeds, rng = StableRNG(seed))
        people = individuals(state)
        @test !any(is_isolated(ind) for ind in people if ind.state[:arm] === :control)
        @test any(is_isolated(ind) for ind in people if ind.state[:arm] === :intervention)
        data = trial_data(state, design; end_of_follow_up = 1000.0)
        for cluster in groupby(data, :cluster)
            push!(attack[first(cluster.arm)], mean(cluster.event))
        end
    end
    @test median(attack["intervention"]) ≈ cluster_final_size(r0 / (1 + onset), 0.0) atol = 0.02
    @test median(attack["control"]) ≈ cluster_final_size(r0, 0.0) atol = 0.02
end

@testset "EpiBranch allocation of named clusters" begin
    outbreak = ModelSpec(
        MixingProcess(;
            population = Population(fill(20, 4)), mixing_by = (:community,),
            rate = (a, b) -> a == b ? 0.1 : 0.0
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    allocation = Dict(
        c => (arm = c <= 2 ? :intervention : :control, intervention_time = c <= 2 ? 0.0 : Inf)
            for c in 1:4
    )
    design = AllocatedClusters(; cluster = :community, allocation)
    model = add_design(outbreak, design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.5))
    state = simulate(model; initial_cases = [1, 21, 41, 61], rng = StableRNG(1))
    table = person_table(state, design)
    again = AllocatedClusters(; cluster = :community, allocation = copy(allocation))
    @test again !== design
    @test hash(again) == hash(design)
    @test again != AllocatedClusters(; cluster = :community, allocation = allocation, coverage = 0.5)
    @test all(table.eligible)
    partial = AllocatedClusters(; cluster = :community, allocation, coverage = 0.5)
    partial_model = add_design(outbreak, partial, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.5))
    half = person_table(simulate(partial_model; initial_cases = [1, 21, 41, 61], rng = StableRNG(1)), partial)
    @test 0.3 < sum(half.eligible) / nrow(half) < 0.7
    @test nrow(person_table(state, again)) == nrow(person_table(state, design))
    @test all(table.arm[table.cluster .<= 2] .== "intervention")
    @test all(table.arm[table.cluster .> 2] .== "control")
end
