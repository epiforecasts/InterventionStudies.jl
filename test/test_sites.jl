@testset "risk and ranking of sites" begin
    hazard = fill(0.01, 100)
    @test site_risk(hazard, 10, 30) ≈ 1 - exp(-0.3)
    @test site_risk(hazard, 90, 30) ≈ 1 - exp(-0.1)
    @test_throws ArgumentError site_risk(hazard, 0, 0)

    scenarios = [
        Dict(:a => fill(0.001, 50), :b => fill(0.02, 50), :c => fill(0.01, 50)),
        Dict(:a => fill(0.003, 50), :b => fill(0.01, 50)),
    ]
    @test rank_sites(scenarios, 0, 30) == [:b, :c, :a]
end

@testset "a site missing from a scenario counts as zero risk" begin
    scenarios = [
        Dict(:a => fill(0.01, 50), :b => fill(0.008, 50)),
        Dict(:b => fill(0.008, 50)),
    ]
    @test rank_sites(scenarios, 0, 30) == [:b, :a]
    @test_throws ArgumentError rank_sites(Dict{Symbol, Vector{Float64}}[], 0, 30)
end
