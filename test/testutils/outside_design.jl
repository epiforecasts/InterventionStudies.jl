# A design written outside InterventionStudies, through its public interface
# only: clusters are randomised to high or low coverage of an intervention that
# both arms are offered at the same time.
struct CoverageTrial <: AbstractDesign
    cluster::Symbol
    high::Float64
    low::Float64
    time::Float64
end

InterventionStudies.allocation_unit(d::CoverageTrial) = Clusters(d.cluster)

InterventionStudies.assign(d::CoverageTrial, rng) =
    (arm = rand(rng) < 0.5 ? :intervention : :control, intervention_time = d.time)

InterventionStudies.receives_intervention(d::CoverageTrial, allocation, rng) =
    rand(rng) < (allocation.arm === :intervention ? d.high : d.low)

# Analysed as a cluster-randomised trial in which follow-up starts when both
# arms are offered the intervention.
InterventionStudies.analysis_data(table, d::CoverageTrial; kwargs...) =
    InterventionStudies.analysis_data(
    table, ClusterRandomised(; cluster = d.cluster, intervention_time = d.time); kwargs...
)
