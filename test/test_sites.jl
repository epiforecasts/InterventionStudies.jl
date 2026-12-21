using DataFrames

@testset "infection hazard bins times by day" begin
    @test infection_hazard(DataFrame(event_time = [1.0, NaN])) ≈ [0.0, -log(1 - 1 / 2)]
    @test infection_hazard(DataFrame(event_time = [0.0, 0.999, 1.0, NaN, NaN, NaN])) ≈
        [-log(1 - 2 / 6), -log(1 - 1 / 4)]
    @test infection_hazard(DataFrame(event_time = [3.5, NaN])) ≈ [0.0, 0.0, 0.0, -log(1 - 1 / 2)]
end

@testset "infection hazard with nobody infected" begin
    @test infection_hazard(DataFrame(event_time = [NaN, NaN])) == [0.0]
    @test infection_hazard(DataFrame(event_time = Float64[])) == [0.0]
    @test infection_hazard(DataFrame(event_time = [missing, missing])) == [0.0]
end

@testset "infection hazard with missing times and excluded rows" begin
    table = DataFrame(
        event_time = [0.5, missing, 1.5, NaN, 0.1],
        index = [false, false, missing, false, true]
    )
    @test infection_hazard(table) ≈ [-log(1 - 2 / 5), -log(1 - 1 / 3)]
    @test infection_hazard(table; exclude = :index) ≈ [-log(1 - 1 / 4), -log(1 - 1 / 3)]
    @test infection_hazard(DataFrame(t = [2.0, NaN]); event_time = :t) ≈ [0.0, 0.0, -log(1 - 1 / 2)]
end

@testset "site hazards" begin
    table = DataFrame(
        site = [:a, :a, :b, :b, :b, :c],
        event_time = [0.5, NaN, 1.5, 0.5, NaN, 0.2],
        index = [false, false, false, false, false, true]
    )
    hazards = site_hazards(table; site = :site)
    @test Set(keys(hazards)) == Set([:a, :b, :c])
    @test hazards[:a] ≈ [-log(1 - 1 / 2)]
    @test hazards[:b] ≈ [-log(1 - 1 / 3), -log(1 - 1 / 2)]
    @test hazards[:c] ≈ infection_hazard(DataFrame(event_time = [0.2]))

    excluded = site_hazards(table; site = :site, exclude = :index)
    @test Set(keys(excluded)) == Set([:a, :b])
    @test excluded[:b] ≈ hazards[:b]

    renamed = site_hazards(rename(table, :event_time => :t); site = :site, event_time = :t)
    @test renamed == hazards
end

@testset "a site missing from a scenario counts as zero risk" begin
    scenarios = [
        Dict(:a => fill(0.01, 50), :b => fill(0.008, 50)),
        Dict(:b => fill(0.008, 50)),
    ]
    @test rank_sites(scenarios, 0, 30) == [:b, :a]
    @test_throws ArgumentError rank_sites(Dict{Symbol, Vector{Float64}}[], 0, 30)
end
