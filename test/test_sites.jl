using StableRNGs
using Statistics

@testset "trials at several sites" begin
    hazard = fill(0.01, 100)
    @test site_risk(hazard, 10, 30) ≈ 1 - exp(-0.3)
    @test site_risk(hazard, 90, 30) ≈ 1 - exp(-0.1)
    @test_throws ArgumentError site_risk(hazard, 0, 0)

    scenarios = [
        Dict(:a => fill(0.001, 50), :b => fill(0.02, 50), :c => fill(0.01, 50)),
        Dict(:a => fill(0.003, 50), :b => fill(0.01, 50)),
    ]
    @test rank_sites(scenarios, 0, 30) == [:b, :c, :a]

    # Cases at each site are binomial with the risk over follow-up, the
    # intervention lowering the hazard by a factor 1 - efficacy.
    hazards = Dict(:a => fill(0.01, 100), :b => fill(0.002, 100))
    participants = Dict(:a => 1000, :b => 3000)
    rng = StableRNG(41)
    trials = [
        simulate_site_trial(rng, hazards, participants; start = 10, follow_up = 30, efficacy = 0.5)
            for _ in 1:4000
    ]
    expected_control = 500 * (1 - exp(-0.3)) + 1500 * (1 - exp(-0.06))
    expected_intervention = 500 * (1 - exp(-0.15)) + 1500 * (1 - exp(-0.03))
    @test mean(t.cases_control for t in trials) ≈ expected_control rtol = 0.01
    @test mean(t.cases_intervention for t in trials) ≈ expected_intervention rtol = 0.01
    @test all(t.n_intervention + t.n_control == 4000 for t in trials)
    # A site with no simulated epidemic has no cases.
    none = simulate_site_trial(rng, hazards, Dict(:z => 100); start = 0, follow_up = 30, efficacy = 0.0)
    @test none.cases_control + none.cases_intervention == 0
end
