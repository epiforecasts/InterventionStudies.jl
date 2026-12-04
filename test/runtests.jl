using InterventionStudies
using Test

@testset "InterventionStudies" begin
    include("test_arm_counts.jl")
    include("test_estimators.jl")
    include("test_epibranch_final_size.jl")
    include("test_quality.jl")
end
