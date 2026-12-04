using EpiBranch
using Distributions
using StableRNGs
using Statistics

# Two-group final size of a 1:1 trial in a closed, well-mixed population:
# z_c = 1 - exp(-R0 zbar), with z_v = 1 - exp(-(1 - e) R0 zbar) for a leaky
# vaccine and z_v = (1 - e) z_c for an all-or-nothing one, zbar = (z_c + z_v) / 2.
function two_arm_final_size(all_or_nothing::Bool; efficacy, r0)
    zc, zv = 0.5, 0.5
    for _ in 1:10_000
        zbar = (zc + zv) / 2
        zc = 1 - exp(-r0 * zbar)
        zv = all_or_nothing ? (1 - efficacy) * zc : 1 - exp(-(1 - efficacy) * r0 * zbar)
    end
    return zc, zv
end

@testset "EpiBranch trial against final size" begin
    efficacy, r0, n = 0.6, 2.0, 3000
    randomise = (rng, ind) -> (ind.state[:arm] = rand(rng) < 0.5 ? :vaccine : :control)
    for (all_or_nothing, mode) in ((false, LeakyMode()), (true, AllOrNothingMode()))
        vaccinate_arm = MassVaccination(
            efficacy = efficacy, mode = mode,
            eligibility_time = (rng, ind) -> ind.state[:arm] == :vaccine ? 0.0 : Inf
        )
        model = ModelSpec(
            HomogeneousProcess(; transmission_rate = r0, population_size = n);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = Exponential(1.0), terminal = true
                ),
            ],
            attributes = randomise, interventions = [vaccinate_arm]
        )
        ratio, hazard = Float64[], Float64[]
        for seed in 1:80
            state = simulate(model; n_initial = 10, rng = StableRNG(seed))
            c = arm_counts(linelist(state; infected_only = false); exclude = :index)
            c.cases_control / c.n_control < 0.1 && continue
            push!(ratio, estimate_efficacy(AttackRateRatio(), c).efficacy)
            push!(hazard, estimate_efficacy(CumulativeHazardRatio(), c).efficacy)
        end
        zc, zv = two_arm_final_size(all_or_nothing; efficacy, r0)
        @test length(ratio) >= 60
        @test median(ratio) ≈ 1 - zv / zc atol = 0.02
        @test median(hazard) ≈ 1 - log1p(-zv) / log1p(-zc) atol = 0.02
    end
end
