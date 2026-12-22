# A simulator written outside InterventionStudies, through its public
# interface only. People in clusters of equal size are infected at a constant
# hazard from outside, with no transmission between them. The intervention is
# a leaky efficacy, which multiplies the hazard of a person by `1 - efficacy`
# from their intervention time. For rings, the first person of each cluster is
# the detected case and the others are the contacts traced from them.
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

# One simulated study: a named tuple of columns, which Tables.jl reads as a
# table, and further attributes of the people that `columns` can ask for.
struct ConstantHazardRun
    columns::NamedTuple
    attributes::NamedTuple
end

function simulate_study(rng, study::ConstantHazardStudy)
    m, design = study.model, study.design
    n = m.clusters * m.cluster_size
    cluster = repeat(1:m.clusters; inner = m.cluster_size)
    unit = InterventionStudies.allocation_unit(design)
    allocations = _allocate(rng, unit, design, cluster)
    eligible = [InterventionStudies.receives_intervention(design, a, rng) for a in allocations]
    enrolment = _enrolment(rng, unit, cluster, m.end_time)
    index = _index(unit, cluster)
    intervention_time = [
        e ? enrol + Float64(a.intervention_time) : Inf
            for (a, e, enrol) in zip(allocations, eligible, enrolment)
    ]
    event_time = [
        i ? NaN : _event_time(rng, m, study.efficacy, t)
            for (i, t) in zip(index, intervention_time)
    ]
    columns = (
        id = collect(1:n), index, event_time,
        arm = [String(a.arm) for a in allocations], intervention_time, eligible, cluster,
    )
    unit isa Rings && (columns = merge(columns, (; enrolment_time = enrolment)))
    return ConstantHazardRun(columns, (; age_group = mod.(1:n, 3)))
end

_allocate(rng, ::Individuals, design, cluster) =
    [InterventionStudies.assign(design, rng, i) for i in eachindex(cluster)]
function _allocate(rng, ::Clusters, design, cluster)
    by_cluster = Dict(c => InterventionStudies.assign(design, rng, c) for c in unique(cluster))
    return [by_cluster[c] for c in cluster]
end
# A ring is named by the id of the case it forms around.
function _allocate(rng, ::Rings, design, cluster)
    by_ring = Dict(
        c => InterventionStudies.assign(design, rng, findfirst(==(c), cluster)) for c in unique(cluster)
    )
    return [by_ring[c] for c in cluster]
end
_allocate(rng, unit::AbstractUnit, design, cluster) =
    throw(ArgumentError("ConstantHazard does not support $(typeof(unit))"))

# Rings are enrolled at times of their own, when the contacts are traced.
function _enrolment(rng, ::Rings, cluster, end_time)
    by_ring = Dict(c => end_time / 3 * rand(rng) for c in unique(cluster))
    return [by_ring[c] for c in cluster]
end
_enrolment(rng, ::AbstractUnit, cluster, end_time) = zeros(length(cluster))

_index(::Rings, cluster) = [i == 1 || cluster[i] != cluster[i - 1] for i in eachindex(cluster)]
_index(::AbstractUnit, cluster) = falses(length(cluster))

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

function InterventionStudies.person_table(
        run::ConstantHazardRun, design = nothing; event = :infection, columns = ()
    )
    event == :infection || throw(ArgumentError("ConstantHazard records only the event :infection"))
    extra = Tuple(name for name in Symbol.(columns) if !haskey(run.columns, name))
    for name in extra
        haskey(run.attributes, name) ||
            throw(ArgumentError("ConstantHazard has no attribute $name"))
    end
    return merge(run.columns, run.attributes[extra])
end

# An adaptive trial in a population with a constant hazard from outside: each
# participant is infected at the hazard of their arm from enrolment, whatever
# the others do, so their case time is drawn when they enrol. `efficacy` is
# the leaky efficacy of the intervention, given on the day of enrolment.
function InterventionStudies.simulate_trial(
        rng, model::ConstantHazard, design::AdaptiveTrial, efficacy::Real;
        end_of_follow_up::Real, event::Symbol = :infection
    )
    event == :infection || throw(ArgumentError("ConstantHazard records only the event :infection"))
    end_of_follow_up > design.enrolment_end ||
        throw(ArgumentError("end_of_follow_up must be after enrolment ends"))
    treated, enrolment, case_time, allocation = Bool[], Float64[], Float64[], Float64[]
    for look in 0:design.interval:(design.enrolment_end - 1)
        summary = InterventionStudies.adaptive_summary(treated, enrolment, case_time, look, design)
        p = InterventionStudies.allocation_probability(design.rule, rng, summary)
        days = look:(min(look + design.interval, design.enrolment_end) - 1)
        append!(allocation, fill(p, length(days)))
        for day in days, _ in 1:_poisson(rng, design.enrolment_rate)
            push!(treated, rand(rng) < p)
            push!(enrolment, day)
            rate = model.hazard * (last(treated) ? 1 - efficacy : 1.0)
            push!(case_time, rate > 0 ? day + randexp(rng) / rate : Inf)
        end
    end
    append!(allocation, fill(last(allocation), floor(Int, end_of_follow_up) + 1 - length(allocation)))
    arm, entry, time, seen, enrolled = String[], Float64[], Float64[], Bool[], Float64[]
    for i in eachindex(treated)
        start = enrolment[i] + design.count_from
        stop = min(float(end_of_follow_up), enrolment[i] + design.follow_up)
        (case_time[i] > start && stop > start) || continue
        push!(arm, treated[i] ? "intervention" : "control")
        push!(entry, start)
        push!(time, min(case_time[i], stop))
        push!(seen, case_time[i] <= stop)
        push!(enrolled, enrolment[i])
    end
    return (
        data = (; arm, entry, time, event = seen, enrolment = enrolled), allocation,
        state = (; treated, enrolment, case_time),
    )
end

function _poisson(rng, mean)
    count, t = 0, randexp(rng)
    while t < mean
        count += 1
        t += randexp(rng)
    end
    return count
end
