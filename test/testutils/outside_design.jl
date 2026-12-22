# A design written outside InterventionStudies, through its public interface
# only: clusters are randomised to high or low coverage of an intervention
# offered to both arms at the same time.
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

# A cluster-randomised design with an analysis of its own, which reads the
# keywords the package passes: `columns`, `analysis_time` and `cluster`. The
# intervention arm receives the intervention at the start, the control arm
# never does.
struct ClusterVersusNone <: AbstractDesign end

InterventionStudies.allocation_unit(::ClusterVersusNone) = Clusters(:cluster)

InterventionStudies.assign(::ClusterVersusNone, rng) =
    rand(rng) < 0.5 ? (arm = :intervention, intervention_time = 0.0) :
    (arm = :control, intervention_time = Inf)

function InterventionStudies.analysis_data(
        table, ::ClusterVersusNone; end_of_follow_up::Real = Inf, analysis_time::Real = Inf,
        cluster::Symbol = :cluster, columns = ()
    )
    stop = min(end_of_follow_up, analysis_time)
    isfinite(stop) || throw(ArgumentError("follow-up needs a finite end"))
    in_study = (table.arm .== "intervention") .| (table.arm .== "control")
    seen = [t <= stop for t in table.event_time]
    kept = NamedTuple{Tuple(Symbol.(columns))}(Tuple(getproperty(table, Symbol(name))[in_study] for name in columns))
    return merge(
        (
            arm = String.(table.arm[in_study]), cluster = getproperty(table, cluster)[in_study],
            time = ifelse.(seen, table.event_time, stop)[in_study], event = seen[in_study],
        ),
        kept
    )
end

# A unit of allocation that no simulator here knows.
struct Couples <: AbstractUnit end
struct CouplesTrial <: AbstractDesign end
InterventionStudies.allocation_unit(::CouplesTrial) = Couples()
InterventionStudies.assign(::CouplesTrial, rng) = (arm = :control, intervention_time = Inf)
