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
    design = IndividuallyRandomised()
    for all_or_nothing in (false, true)
        base = ModelSpec(
            HomogeneousProcess(; transmission_rate = r0, population_size = n);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = Exponential(1.0), terminal = true
                ),
            ]
        )
        # An all-or-nothing vaccine protects a share `efficacy` fully; a leaky one
        # reduces the hazard of everyone vaccinated by `efficacy`.
        vaccine = all_or_nothing ?
            (when -> MassVaccination(; eligibility_time = when, all_or_nothing_efficacy = efficacy, leaky_efficacy = 1.0)) :
            (when -> MassVaccination(; eligibility_time = when, leaky_efficacy = efficacy))
        model = add_design(base, design, vaccine)
        ratio, hazard = Float64[], Float64[]
        for seed in 1:80
            state = simulate(model; n_initial = 10, rng = StableRNG(seed))
            c = arm_counts(linelist(state; infected_only = false); outcome = :infected, exclude = :index)
            c.cases_control / c.n_control < 0.1 && continue
            push!(ratio, estimate_effect(AttackRateRatio(), c).effect)
            push!(hazard, estimate_effect(CumulativeHazardRatio(), c).effect)
        end
        zc, zv = two_arm_final_size(all_or_nothing; efficacy, r0)
        @test length(ratio) >= 60
        @test median(ratio) ≈ 1 - zv / zc atol = 0.02
        @test median(hazard) ≈ 1 - log1p(-zv) / log1p(-zc) atol = 0.02
    end
end
