"""
    AbstractDesign

Supertype of study designs. A design says which unit it allocates
([`allocation_unit`](@ref)), how one unit is allocated ([`assign`](@ref)), and
who in a unit receives the intervention ([`receives_intervention`](@ref)). Its
analysis data come from [`analysis_data`](@ref), through [`trial_data`](@ref).
"""
abstract type AbstractDesign end

"""
    AbstractUnit

Supertype of the units a design allocates: the people who share an arm and
receive the intervention at the same time. A simulator supports a design by
supporting its unit, see [`add_design`](@ref), so a new design whose unit is
one of [`Individuals`](@ref), [`Clusters`](@ref) or [`Rings`](@ref) runs on
every simulator that supports that unit.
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

Rings are formed during the outbreak: when a case is detected, the contacts
traced from it form a ring, and everyone in the ring shares one allocation.
The intervention time of a ring is counted from its enrolment, the time its
members are traced.
"""
struct Rings <: AbstractUnit end

"""
    allocation_unit(design) -> AbstractUnit

The unit `design` allocates. Every design defines this method.
"""
function allocation_unit end

"""
    assign(design, rng) -> (; arm, intervention_time)

Draw the allocation of one unit of `design`: its `arm`, a `Symbol` such as
`:intervention` or `:control`, and its `intervention_time`, when its members
receive the intervention (`Inf` for never). For [`Rings`](@ref) the
intervention time is counted from the ring's enrolment. Every design defines
this method.
"""
function assign end

"""
    receives_intervention(design, allocation, rng) -> Bool

Whether one person receives the intervention when their unit does, drawn for
each person given their unit's `allocation`, as [`assign`](@ref) returned it.
The default is `true`; a design with coverage below one, such as
[`ClusterRandomised`](@ref), draws it.
"""
receives_intervention(::AbstractDesign, allocation, rng) = true

# The arm and intervention time of a unit in a two-arm design.
function _two_arm(rng, allocation, intervention_time, control_intervention_time)
    return rand(rng) < allocation ?
        (arm = :intervention, intervention_time = Float64(intervention_time)) :
        (arm = :control, intervention_time = Float64(control_intervention_time))
end
