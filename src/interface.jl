"""
    AbstractDesign

Supertype of study designs. A design defines its unit of allocation
([`allocation_unit`](@ref)), the allocation of one unit ([`assign`](@ref)),
the people in a unit who receive the intervention
([`receives_intervention`](@ref)) and its analysis data
([`analysis_data`](@ref), called by [`trial_data`](@ref)).
"""
abstract type AbstractDesign end

"""
    AbstractUnit

Supertype of units of allocation: groups of people who share an arm and
receive the intervention at the same time. A simulator supports a design by
supporting its unit (see [`add_design`](@ref)). A new design with one of the
units [`Individuals`](@ref), [`Clusters`](@ref) or [`Rings`](@ref) therefore
runs on every simulator that supports that unit.
"""
abstract type AbstractUnit end

"""
    Individuals()

Each person is allocated on their own.
"""
struct Individuals <: AbstractUnit end

"""
    Clusters(key)

Everyone with the same value of the attribute `key`, such as a community or a
household, shares one allocation.
"""
struct Clusters <: AbstractUnit
    key::Symbol
end

"""
    Rings()

Rings formed during the outbreak by contact tracing: the contacts traced from
a detected case form a ring, and everyone in it shares one allocation. A ring
is enrolled when its members are traced, and its intervention time is counted
from then.
"""
struct Rings <: AbstractUnit end

"""
    allocation_unit(design) -> AbstractUnit

The unit of allocation of `design`. Every design defines this method.
"""
function allocation_unit end

"""
    assign(design, rng) -> (; arm, intervention_time)

Draw the allocation of one unit of `design`: its `arm`, a `Symbol` such as
`:intervention` or `:control`, and its `intervention_time`, the time at which
its members receive the intervention (`Inf` for never). For [`Rings`](@ref)
the intervention time is a delay from enrolment. Every design defines this
method.
"""
function assign end

"""
    assign(design, rng, unit) -> (; arm, intervention_time)

Draw the allocation of the named `unit` of `design`: the value of the cluster
attribute for [`Clusters`](@ref), the id of the person for
[`Individuals`](@ref). A simulator calls this method. The default calls
`assign(design, rng)`, so a design that allocates every unit alike defines only
that. A design that allocates named units, such as [`AllocatedClusters`](@ref),
defines this one.
"""
assign(design, rng, unit) = assign(design, rng)

"""
    receives_intervention(design, allocation, rng) -> Bool

Draw whether one person receives the intervention at the intervention time of
their unit, given the `allocation` of the unit from [`assign`](@ref). The
default is `true`. A design with coverage below one, such as
[`ClusterRandomised`](@ref), draws it, with coverage that may depend on the
arm.
"""
receives_intervention(::AbstractDesign, allocation, rng) = true

# The arm and intervention time of a unit in a two-arm design.
function _two_arm(rng, allocation, intervention_time, control_intervention_time)
    return rand(rng) < allocation ?
        (arm = :intervention, intervention_time = Float64(intervention_time)) :
        (arm = :control, intervention_time = Float64(control_intervention_time))
end
