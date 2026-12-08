using InterventionStudies
using Test

@testset "InterventionStudies" begin
    include("test_trial_data.jl")
    include("test_arm_counts.jl")
    include("test_estimators.jl")
    include("test_cox.jl")
    include("test_frailty.jl")
    include("test_smith1984.jl")
    include("test_cluster.jl")
    include("test_sequential.jl")
    include("test_group_sequential.jl")
    include("test_stepped_wedge.jl")
    include("test_adaptive.jl")
    include("test_sites.jl")
    include("test_test_negative.jl")
    include("test_case_ascertained.jl")
    include("test_epibranch_final_size.jl")
    include("test_epibranch_trial.jl")
    include("test_epibranch_cluster.jl")
    include("test_epibranch_stepped_wedge.jl")
    include("test_epibranch_ring.jl")
    include("test_epibranch_household.jl")
    include("test_epibranch_adaptive.jl")
    include("test_epibranch_sites.jl")
    include("test_outside.jl")
    include("test_quality.jl")
end
