using DataFrames
using Random

@testset "check_analysis_data" begin
    rng = Xoshiro(5)
    n = 200
    table = DataFrame(
        arm = rand(rng, ["intervention", "control"], n),
        event_time = [rand(rng) < 0.5 ? round(60 * rand(rng); digits = 1) : NaN for _ in 1:n],
        cluster = rand(rng, 1:10, n), eligible = true,
        enrolment_time = round.(20 .* rand(rng, n); digits = 1),
        intervention_time = rand(rng, [5.0, 10.0, 20.0], n),
    )
    times = [10.0, 30.0]
    @testset "every design of the package passes" begin
        for (design, kwargs) in (
                (IndividuallyRandomised(), (; end_of_follow_up = 70.0)),
                (ClusterRandomised(), (; count_from = 3.0, end_of_follow_up = 80.0)),
                (AllocatedClusters(allocation = Dict(1 => (arm = :control, intervention_time = Inf))), (; end_of_follow_up = 80.0)),
                (RingTrial(), (; count_until = 40.0)),
                (SteppedWedge(steps = 3, step_length = 10.0), (; end_of_follow_up = 55.0)),
            )
            @test check_analysis_data(table, design, times; kwargs...) === nothing
        end
    end

    struct IgnoresEverything <: AbstractDesign end
    struct IgnoresAnalysisTime <: AbstractDesign end
    struct KeepsLaterEvents <: AbstractDesign end
    struct IgnoresColumns <: AbstractDesign end
    struct IgnoresCluster <: AbstractDesign end
    InterventionStudies.allocation_unit(::IgnoresCluster) = Clusters(:cluster)
    InterventionStudies.analysis_data(table, ::IgnoresAnalysisTime; analysis_time = Inf, kwargs...) =
        InterventionStudies.analysis_data(table, IndividuallyRandomised(); kwargs...)
    function InterventionStudies.analysis_data(table, ::KeepsLaterEvents; analysis_time = Inf, kwargs...)
        data = InterventionStudies.analysis_data(table, IndividuallyRandomised(); kwargs...)
        data.time .= min.(data.time, analysis_time)
        return data
    end
    InterventionStudies.analysis_data(table, ::IgnoresEverything; end_of_follow_up, kwargs...) =
        InterventionStudies.analysis_data(table, IndividuallyRandomised(); end_of_follow_up)
    InterventionStudies.analysis_data(table, ::IgnoresColumns; columns = (), kwargs...) =
        InterventionStudies.analysis_data(table, IndividuallyRandomised(); kwargs...)
    InterventionStudies.analysis_data(table, ::IgnoresCluster; cluster = :cluster, kwargs...) =
        InterventionStudies.analysis_data(table, ClusterRandomised(); kwargs...)

    @testset "a design that ignores a keyword fails" begin
        kwargs = (; end_of_follow_up = 70.0)
        @test_throws "follow-up after" check_analysis_data(table, IgnoresEverything(), times; kwargs...)
        @test_throws "follow-up after" check_analysis_data(table, IgnoresAnalysisTime(), times; kwargs...)
        @test_throws "not hold exactly the cases" check_analysis_data(table, KeepsLaterEvents(), times; kwargs...)
        @test_throws "columns does not keep" check_analysis_data(table, IgnoresColumns(), times; kwargs...)
        @test_throws "cluster does not read" check_analysis_data(table, IgnoresCluster(), times; kwargs...)
    end

    @testset "a table that cannot show the fault is refused" begin
        @test_throws ArgumentError check_analysis_data(table, IndividuallyRandomised(), [100.0]; end_of_follow_up = 70.0)
        @test_throws ArgumentError check_analysis_data(table, IndividuallyRandomised(), Float64[]; end_of_follow_up = 70.0)
    end
end
