# A simulator written outside InterventionStudies, through its public
# interface only. People in clusters of equal size are infected at a constant
# hazard from outside, with no transmission between them. The intervention is
# a leaky efficacy, which multiplies the hazard of a person by `1 - efficacy`
# from their intervention time.
struct ConstantHazard
    clusters::Int
    cluster_size::Int
    hazard::Float64
    end_time::Float64
end

struct ConstantHazardStudy{D <: AbstractDesign}
    model::ConstantHazard
    design::D
    efficacy::Float64
end

InterventionStudies.add_design(model::ConstantHazard, design::AbstractDesign, efficacy::Real) =
    ConstantHazardStudy(model, design, Float64(efficacy))

# One simulated study: a named tuple of columns, which Tables.jl reads as a table.
struct ConstantHazardRun
    columns::NamedTuple
end

function simulate_study(rng, study::ConstantHazardStudy)
    m, design = study.model, study.design
    n = m.clusters * m.cluster_size
    cluster = repeat(1:m.clusters; inner = m.cluster_size)
    unit = InterventionStudies.allocation_unit(design)
    allocations = _allocate(rng, unit, design, cluster)
    eligible = [InterventionStudies.receives_intervention(design, a, rng) for a in allocations]
    intervention_time = [e ? Float64(a.intervention_time) : Inf for (a, e) in zip(allocations, eligible)]
    event_time = [_event_time(rng, m, study.efficacy, t) for t in intervention_time]
    return ConstantHazardRun(
        (
            id = collect(1:n), index = falses(n), event_time,
            arm = [String(a.arm) for a in allocations], intervention_time, eligible, cluster,
        )
    )
end

_allocate(rng, ::Individuals, design, cluster) =
    [InterventionStudies.assign(design, rng, i) for i in eachindex(cluster)]
function _allocate(rng, ::Clusters, design, cluster)
    by_cluster = Dict(c => InterventionStudies.assign(design, rng, c) for c in unique(cluster))
    return [by_cluster[c] for c in cluster]
end
_allocate(rng, unit::AbstractUnit, design, cluster) =
    throw(ArgumentError("ConstantHazard does not support $(typeof(unit))"))

# The hazard is `hazard` before the intervention and `hazard * (1 - efficacy)`
# after it, so a unit exponential draw is spent at the first rate up to the
# intervention time and at the second after it.
function _event_time(rng, m, efficacy, intervention_time)
    spent = randexp(rng)
    t = spent / m.hazard
    if t > intervention_time
        reduced = m.hazard * (1 - efficacy)
        remaining = spent - m.hazard * intervention_time
        t = reduced > 0 ? intervention_time + remaining / reduced : Inf
    end
    return t <= m.end_time ? t : NaN
end

function InterventionStudies.person_table(run::ConstantHazardRun, design = nothing; event = :infection)
    event == :infection || throw(ArgumentError("ConstantHazard records only the event :infection"))
    return run.columns
end
