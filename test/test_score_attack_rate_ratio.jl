using DataFrames
using Distributions

@testset "ScoreAttackRateRatio" begin
    # Independent reference: the interval is the set of ratios whose score
    # statistic is within the normal quantile, found on a fine grid, with the
    # attack rate in the control arm maximised over a grid as well.
    function grid_interval(x1, n1, x0, n0, level)
        zc = quantile(Normal(), (1 + level) / 2)
        keep = Float64[]
        for theta in exp.(range(log(1.0e-4), log(1.0e3); length = 4001))
            p0s = range(1.0e-9, min(1, 1 / theta) - 1.0e-9; length = 20001)
            ll(p0) = (
                x1 * log(theta * p0) + (n1 - x1) * log1p(-theta * p0) +
                    x0 * log(p0) + (n0 - x0) * log1p(-p0)
            )
            p0 = p0s[argmax(ll.(p0s))]
            p1 = theta * p0
            v = p1 * (1 - p1) / n1 + theta^2 * p0 * (1 - p0) / n0
            abs(x1 / n1 - theta * x0 / n0) / sqrt(v) <= zc && push!(keep, theta)
        end
        return (1 - maximum(keep), 1 - minimum(keep))
    end

    @testset "an arm without cases" begin
        r = estimate_effect(ScoreAttackRateRatio(), ArmCounts(0, 2000, 6, 2000))
        @test r.effect == 1.0
        @test r.upper == 1.0
        lo, _ = grid_interval(0, 2000, 6, 2000, 0.95)
        @test r.lower ≈ lo atol = 0.01
        @test 0 < r.lower < 1

        r = estimate_effect(ScoreAttackRateRatio(), ArmCounts(6, 2000, 0, 2000))
        @test r.effect == -Inf
        @test r.lower == -Inf
        @test isfinite(r.upper)

        r = estimate_effect(ScoreAttackRateRatio(), ArmCounts(0, 50, 0, 50))
        @test isnan(r.lower) && isnan(r.upper)
    end

    @testset "both arms have cases" begin
        for (x1, n1, x0, n0) in [(3, 200, 12, 210), (20, 500, 40, 480), (1, 30, 5, 25)]
            c = ArmCounts(x1, n1, x0, n0)
            r = estimate_effect(ScoreAttackRateRatio(), c)
            @test r.effect ≈ estimate_effect(AttackRateRatio(), c).effect
            lo, hi = grid_interval(x1, n1, x0, n0, 0.95)
            @test r.lower ≈ lo atol = 0.01
            @test r.upper ≈ hi atol = 0.01
        end
        c = ArmCounts(20, 500, 40, 480)
        wide = estimate_effect(ScoreAttackRateRatio(), c; level = 0.99)
        narrow = estimate_effect(ScoreAttackRateRatio(), c; level = 0.9)
        @test wide.lower < narrow.lower < narrow.upper < wide.upper
        @test_throws ArgumentError estimate_effect(ScoreAttackRateRatio(), c; level = 1)
    end

    @testset "analysis data" begin
        data = DataFrame(
            arm = repeat(["intervention", "control"]; inner = 20),
            event = vcat(falses(20), trues(3), falses(17)),
        )
        @test estimate_effect(ScoreAttackRateRatio(), data) ==
            estimate_effect(ScoreAttackRateRatio(), ArmCounts(0, 20, 3, 20))
    end
end
