using StableRNGs

@testset "operating_characteristics by hand" begin
    results = [
        (effect = 0.7, lower = 0.5, upper = 0.9),
        (effect = 0.4, lower = -0.1, upper = 0.7),
        (effect = Inf, lower = NaN, upper = NaN),
        nothing,
    ]
    calls = Ref(0)
    trial = function (rng)
        calls[] += 1
        return results[calls[]]
    end
    oc = operating_characteristics(trial, 4; truth = 0.6)
    @test oc.n_analysed == 3
    @test oc.bias ≈ -0.05
    @test oc.rmse ≈ sqrt((0.1^2 + 0.2^2) / 2)
    @test oc.coverage == 2 / 3
    @test oc.power == 1 / 3

    draw = rng -> (e = rand(rng); (effect = e, lower = e - 0.1, upper = e + 0.1))
    positional = operating_characteristics(StableRNG(2), draw, 20; truth = 0.5)
    @test positional == operating_characteristics(draw, 20; truth = 0.5, rng = StableRNG(2))

    @test_throws ArgumentError operating_characteristics(rng -> nothing, 0; truth = 0.5)
    @test_throws ArgumentError operating_characteristics(StableRNG(1), rng -> nothing, 0; truth = 0.5)
end
