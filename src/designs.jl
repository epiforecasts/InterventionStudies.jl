"""
    AbstractDesign

Supertype of study designs. A design says who is allocated to which arm and
when each arm receives the intervention.
"""
abstract type AbstractDesign end

"""
    IndividuallyRandomised(; allocation = 0.5, vaccination_time = 0.0,
                           control_vaccination_time = Inf)

A two-arm vaccine trial randomised by person. Each participant is allocated to
the vaccine arm with probability `allocation` and to the control arm
otherwise. The vaccine arm is vaccinated at `vaccination_time`. The control
arm is vaccinated at `control_vaccination_time`: `Inf` for never, a finite
time for deferred vaccination, which ends the comparison between the arms.
"""
struct IndividuallyRandomised <: AbstractDesign
    allocation::Float64
    vaccination_time::Float64
    control_vaccination_time::Float64
    function IndividuallyRandomised(allocation, vaccination_time, control_vaccination_time)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        control_vaccination_time > vaccination_time || throw(
            ArgumentError("control_vaccination_time must be after vaccination_time")
        )
        return new(allocation, vaccination_time, control_vaccination_time)
    end
end

IndividuallyRandomised(;
    allocation::Real = 0.5, vaccination_time::Real = 0.0,
    control_vaccination_time::Real = Inf
) = IndividuallyRandomised(allocation, vaccination_time, control_vaccination_time)

"""
    add_design(model, design; kwargs...)

Add the allocation and vaccination of `design` to a transmission model, so
that simulations of the model include the study.

Methods are defined in package extensions for the simulators that support
them. With EpiBranch.jl loaded, `model` is an `EpiBranch.ModelSpec`. The arm is
drawn for each person as the attribute `:arm` (`:vaccine` or `:control`), and
the keywords are passed to the `MassVaccination` that vaccinates each arm,
for example `efficacy` and `mode`.
"""
function add_design end
