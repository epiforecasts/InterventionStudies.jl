"""
    IndividuallyRandomised(; allocation = 0.5, intervention_time = 0.0,
                           control_intervention_time = Inf, participation = 1.0)

A two-arm trial randomised by person. A share `participation` of the
population is enrolled. Each participant is allocated to the intervention arm
with probability `allocation` and to the control arm otherwise. The
intervention arm receives the intervention at `intervention_time`, and the
control arm at `control_intervention_time`: `Inf` for never, a finite time for
deferred intervention, which ends the comparison between the arms. People not
enrolled are in the arm `:not_enrolled` and never receive the intervention.
"""
struct IndividuallyRandomised <: AbstractDesign
    allocation::Float64
    intervention_time::Float64
    control_intervention_time::Float64
    participation::Float64
    function IndividuallyRandomised(allocation, intervention_time, control_intervention_time, participation)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        control_intervention_time > intervention_time || throw(
            ArgumentError("control_intervention_time must be after intervention_time")
        )
        0 < participation <= 1 ||
            throw(ArgumentError("participation must be above 0 and at most 1"))
        return new(allocation, intervention_time, control_intervention_time, participation)
    end
end

IndividuallyRandomised(;
    allocation::Real = 0.5, intervention_time::Real = 0.0,
    control_intervention_time::Real = Inf, participation::Real = 1.0
) = IndividuallyRandomised(allocation, intervention_time, control_intervention_time, participation)

allocation_unit(::IndividuallyRandomised) = Individuals()
# The arm is drawn before enrolment, so that a person keeps their arm whatever
# the participation.
function assign(d::IndividuallyRandomised, rng::AbstractRNG)
    allocation = _two_arm(rng, d.allocation, d.intervention_time, d.control_intervention_time)
    d.participation < 1 && rand(rng) >= d.participation &&
        return (arm = :not_enrolled, intervention_time = Inf)
    return allocation
end
receives_intervention(::IndividuallyRandomised, allocation, rng::AbstractRNG) =
    allocation.arm !== :not_enrolled

"""
    ClusterRandomised(; cluster = :community, allocation = 0.5, coverage = 1.0,
                      intervention_time = 0.0, control_intervention_time = Inf)

A two-arm trial randomised by cluster, such as a community or a
household. Each cluster, named by the attribute `cluster`, is allocated to the
intervention arm with probability `allocation` and to the control arm otherwise.

In both arms each person is eligible for the intervention with probability
`coverage`. Eligible people in intervention clusters receive it at
`intervention_time`, and eligible people in control clusters at
`control_intervention_time` (`Inf` for never). Comparing the arms among all
people gives the overall effect, among eligible people the total effect, and
among people not eligible the indirect effect (Halloran and Struchiner). The
direct effect compares eligible with ineligible people in intervention clusters.
"""
struct ClusterRandomised <: AbstractDesign
    cluster::Symbol
    allocation::Float64
    coverage::Float64
    intervention_time::Float64
    control_intervention_time::Float64
    function ClusterRandomised(cluster, allocation, coverage, intervention_time, control_intervention_time)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        0 < coverage <= 1 ||
            throw(ArgumentError("coverage must be above 0 and at most 1"))
        control_intervention_time > intervention_time || throw(
            ArgumentError("control_intervention_time must be after intervention_time")
        )
        return new(cluster, allocation, coverage, intervention_time, control_intervention_time)
    end
end

ClusterRandomised(;
    cluster::Symbol = :community, allocation::Real = 0.5, coverage::Real = 1.0,
    intervention_time::Real = 0.0, control_intervention_time::Real = Inf
) = ClusterRandomised(cluster, allocation, coverage, intervention_time, control_intervention_time)

allocation_unit(d::ClusterRandomised) = Clusters(d.cluster)
assign(d::ClusterRandomised, rng::AbstractRNG) =
    _two_arm(rng, d.allocation, d.intervention_time, d.control_intervention_time)
receives_intervention(d::ClusterRandomised, allocation, rng::AbstractRNG) = rand(rng) < d.coverage

"""
    RingTrial(; allocation = 0.5, intervention_delay = 0.0,
              control_intervention_delay = 21.0)

A ring trial with immediate against delayed intervention, as in the ring
vaccination trial Ebola ça Suffit. A ring holds the contacts, and possibly the
contacts of contacts, of a detected case. It is enrolled when they are traced
and allocated to immediate intervention with probability `allocation`. Rings
allocated to immediate intervention receive it `intervention_delay` after
enrolment, the others `control_intervention_delay` after it. The arms are
labelled `"intervention"` (immediate) and `"control"` (delayed).

Rings are enrolled at different times, and each is followed from its own
enrolment; see [`analysis_data`](@ref).
"""
struct RingTrial <: AbstractDesign
    allocation::Float64
    intervention_delay::Float64
    control_intervention_delay::Float64
    function RingTrial(allocation, intervention_delay, control_intervention_delay)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        intervention_delay >= 0 ||
            throw(ArgumentError("intervention_delay must not be negative"))
        control_intervention_delay > intervention_delay || throw(
            ArgumentError("control_intervention_delay must be longer than intervention_delay")
        )
        return new(allocation, intervention_delay, control_intervention_delay)
    end
end

RingTrial(;
    allocation::Real = 0.5, intervention_delay::Real = 0.0,
    control_intervention_delay::Real = 21.0
) = RingTrial(allocation, intervention_delay, control_intervention_delay)

allocation_unit(::RingTrial) = Rings()
assign(d::RingTrial, rng::AbstractRNG) =
    _two_arm(rng, d.allocation, d.intervention_delay, d.control_intervention_delay)

"""
    SteppedWedge(; cluster = :community, steps, first_step = 0.0, step_length)

A stepped-wedge trial: every cluster, named by the attribute `cluster`, starts
in the control arm and crosses over to the intervention at one of `steps` times,
`first_step`, `first_step + step_length` and so on, drawn at random for each
cluster. Everyone in a cluster receives the intervention when it crosses over. Comparing
clusters that have crossed over with clusters that have not yet, at the same
calendar time, needs an analysis on calendar time, such as a
[`CoxHazardRatio`](@ref) with entry times and no strata by cluster; see
[`trial_data`](@ref).
"""
struct SteppedWedge <: AbstractDesign
    cluster::Symbol
    steps::Int
    first_step::Float64
    step_length::Float64
    function SteppedWedge(cluster, steps, first_step, step_length)
        steps >= 1 || throw(ArgumentError("steps must be at least 1"))
        step_length > 0 || throw(ArgumentError("step_length must be positive"))
        return new(cluster, steps, first_step, step_length)
    end
end

SteppedWedge(;
    cluster::Symbol = :community, steps::Integer, first_step::Real = 0.0,
    step_length::Real
) = SteppedWedge(cluster, steps, first_step, step_length)

"""
    crossover_time(design::SteppedWedge, step)

The time at which clusters allocated to `step` (from 1) cross over to
the intervention.
"""
crossover_time(d::SteppedWedge, step::Integer) = d.first_step + (step - 1) * d.step_length

allocation_unit(d::SteppedWedge) = Clusters(d.cluster)
function assign(d::SteppedWedge, rng::AbstractRNG)
    step = rand(rng, 1:d.steps)
    return (arm = Symbol(:step_, step), intervention_time = crossover_time(d, step))
end

"""
    AllocatedClusters(; cluster = :community, allocation, coverage = 1.0)

A trial in which each cluster, named by the attribute `cluster`, has an
allocation given in advance. `allocation` is a dictionary from the value of the
attribute to a named tuple `(arm, intervention_time)`, such as
`Dict("a" => (arm = :intervention, intervention_time = 0.0), "b" => (arm = :control, intervention_time = Inf))`.
Every cluster of the population needs an entry. Each person is eligible with
probability `coverage`. The analysis data are those of
[`ClusterRandomised`](@ref) with the `intervention_time` of the intervention
and control clusters, so those must be the same within each arm; otherwise
`analysis_data` raises an `ArgumentError`.
"""
struct AllocatedClusters{A <: AbstractDict} <: AbstractDesign
    cluster::Symbol
    allocation::A
    coverage::Float64
    function AllocatedClusters(cluster, allocation::AbstractDict, coverage)
        0 < coverage <= 1 ||
            throw(ArgumentError("coverage must be above 0 and at most 1"))
        for (key, a) in allocation
            a isa NamedTuple && haskey(a, :arm) && haskey(a, :intervention_time) ||
                throw(ArgumentError("the allocation of $key must be a named tuple (arm, intervention_time)"))
        end
        return new{typeof(allocation)}(cluster, allocation, Float64(coverage))
    end
end

AllocatedClusters(; cluster::Symbol = :community, allocation::AbstractDict, coverage::Real = 1.0) =
    AllocatedClusters(cluster, allocation, coverage)

Base.:(==)(a::AllocatedClusters, b::AllocatedClusters) =
    a.cluster == b.cluster && a.allocation == b.allocation && a.coverage == b.coverage
Base.hash(d::AllocatedClusters, h::UInt) = hash(d.coverage, hash(d.allocation, hash(d.cluster, h)))

allocation_unit(d::AllocatedClusters) = Clusters(d.cluster)
assign(d::AllocatedClusters, rng::AbstractRNG) =
    throw(ArgumentError("AllocatedClusters allocates named clusters: call assign with the cluster"))
function assign(d::AllocatedClusters, rng::AbstractRNG, unit)
    haskey(d.allocation, unit) ||
        throw(ArgumentError("no allocation for cluster $(repr(unit))"))
    return d.allocation[unit]
end
receives_intervention(d::AllocatedClusters, allocation, rng::AbstractRNG) = rand(rng) < d.coverage
function analysis_data(table, d::AllocatedClusters; kwargs...)
    times = (_arm_time(d, :intervention), _arm_time(d, :control))
    design = ClusterRandomised(;
        cluster = d.cluster, coverage = d.coverage,
        intervention_time = times[1], control_intervention_time = times[2]
    )
    return analysis_data(table, design; kwargs...)
end

function _arm_time(d::AllocatedClusters, arm::Symbol)
    times = unique(a.intervention_time for a in values(d.allocation) if a.arm === arm)
    length(times) <= 1 || throw(
        ArgumentError("the $arm clusters have different intervention times $(sort(times)), which the analysis data cannot represent")
    )
    return isempty(times) ? (arm === :control ? Inf : 0.0) : Float64(only(times))
end
