using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

# Final size of an SIR epidemic: the attack rate solves 1 - a = exp(-R0 a).
function sir_final_size(r0)
    a = 0.9
    for _ in 1:10_000
        a = 1 - exp(-r0 * a)
    end
    return a
end

@testset "EpiBranch epidemics at several sites" begin
    r0 = [1.5, 2.0, 2.5, 3.0]
    m = 4000
    outbreak = ModelSpec(
        MixingProcess(;
            population = Population(fill(m, length(r0))), mixing_by = (:community,),
            rate = (a, b) -> a == b ? r0[only(a)] / m : 0.0
        );
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    scenarios = map(1:4) do seed
        state = simulate(outbreak; n_initial = 80, rng = StableRNG(seed))
        site_hazards(person_table(state; columns = (:community,)); site = :community, exclude = :index)
    end
    for (site, r) in enumerate(r0), hazards in scenarios
        @test site_risk(hazards[site], 0, length(hazards[site])) ≈ sir_final_size(r) atol = 0.04
    end
    @test rank_sites(scenarios, 0, 365) == [4, 3, 2, 1]
end
