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
    model = add_design(outbreak, design; efficacy, mode = AllOrNothingMode())

    effects = Dict(e => Float64[] for e in (:overall, :total, :indirect, :direct))
    for seed in 1:12
        state = simulate(model; n_initial = 200, rng = StableRNG(seed))
        data = trial_data(state, design; end_of_follow_up = 1000.0)
        @test all(length(unique(g.arm)) == 1 for g in groupby(data, :cluster))
        risk_ratio(d) = estimate_effect(AttackRateRatio(), arm_counts(d; outcome = :event)).effect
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
