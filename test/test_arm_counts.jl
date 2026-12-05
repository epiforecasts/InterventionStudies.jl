using DataFrames

@testset "arm_counts" begin
    df = DataFrame(
        arm = ["intervention", "intervention", "control", "control", "control", missing, "other"],
        infected = [true, false, true, true, false, true, true],
        index = [missing, false, true, false, missing, false, false]
    )
    @test arm_counts(df) == ArmCounts(1, 2, 2, 3)
    @test arm_counts(df; exclude = :index) == ArmCounts(1, 2, 1, 2)

    symbols = DataFrame(group = [:a, :b, :b], case = [true, true, false])
    @test arm_counts(symbols; arm = :group, outcome = :case, intervention = :a, control = "b") ==
        ArmCounts(1, 1, 1, 2)

    @test_throws ArgumentError ArmCounts(3, 2, 0, 1)
    @test_throws ArgumentError ArmCounts(0, 2, -1, 1)
end
