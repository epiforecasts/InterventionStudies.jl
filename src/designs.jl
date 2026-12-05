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

"""
    ClusterRandomised(; cluster = :community, allocation = 0.5, coverage = 1.0,
                      vaccination_time = 0.0, control_vaccination_time = Inf)

A two-arm vaccine trial randomised by cluster, such as a community or a
household. Each cluster, named by the attribute `cluster`, is allocated to the
vaccine arm with probability `allocation` and to the control arm otherwise.

In both arms each person is eligible for vaccination with probability
`coverage`. Eligible people in vaccine clusters are vaccinated at
`vaccination_time`, and eligible people in control clusters at
`control_vaccination_time` (`Inf` for never). Comparing the arms among all
people gives the overall effect, among eligible people the total effect, and
among people not eligible the indirect effect (Halloran and Struchiner). The
direct effect compares eligible with ineligible people in vaccine clusters.
"""
struct ClusterRandomised <: AbstractDesign
    cluster::Symbol
    allocation::Float64
    coverage::Float64
    vaccination_time::Float64
    control_vaccination_time::Float64
    function ClusterRandomised(cluster, allocation, coverage, vaccination_time, control_vaccination_time)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        0 < coverage <= 1 ||
            throw(ArgumentError("coverage must be above 0 and at most 1"))
        control_vaccination_time > vaccination_time || throw(
            ArgumentError("control_vaccination_time must be after vaccination_time")
        )
        return new(cluster, allocation, coverage, vaccination_time, control_vaccination_time)
    end
end

ClusterRandomised(;
    cluster::Symbol = :community, allocation::Real = 0.5, coverage::Real = 1.0,
    vaccination_time::Real = 0.0, control_vaccination_time::Real = Inf
) = ClusterRandomised(cluster, allocation, coverage, vaccination_time, control_vaccination_time)

"""
    RingTrial(; ring = :ring, enrolment = :enrolment_time, allocation = 0.5,
              vaccination_delay = 0.0, control_vaccination_delay = 21.0)

A ring vaccination trial with immediate against delayed vaccination, as in
Ebola ça Suffit. Each ring, the contacts (and possibly contacts of contacts)
of a detected case, is enrolled when that case is detected and allocated to
immediate vaccination with probability `allocation`. Rings allocated to
immediate vaccination are vaccinated `vaccination_delay` after enrolment, the
others `control_vaccination_delay` after it. `ring` and `enrolment` name the
attributes that hold each person's ring and its enrolment time.

Rings are enrolled at different times, so follow-up is counted from each ring's
own enrolment; see [`trial_data`](@ref). The arms are labelled `"vaccine"`
(immediate) and `"control"` (delayed).
"""
struct RingTrial <: AbstractDesign
    ring::Symbol
    enrolment::Symbol
    allocation::Float64
    vaccination_delay::Float64
    control_vaccination_delay::Float64
    function RingTrial(ring, enrolment, allocation, vaccination_delay, control_vaccination_delay)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        vaccination_delay >= 0 ||
            throw(ArgumentError("vaccination_delay must not be negative"))
        control_vaccination_delay > vaccination_delay || throw(
            ArgumentError("control_vaccination_delay must be longer than vaccination_delay")
        )
        return new(ring, enrolment, allocation, vaccination_delay, control_vaccination_delay)
    end
end

RingTrial(;
    ring::Symbol = :ring, enrolment::Symbol = :enrolment_time, allocation::Real = 0.5,
    vaccination_delay::Real = 0.0, control_vaccination_delay::Real = 21.0
) = RingTrial(ring, enrolment, allocation, vaccination_delay, control_vaccination_delay)

"""
    SteppedWedge(; cluster = :community, steps, first_step = 0.0, step_length)

A stepped-wedge trial: every cluster, named by the attribute `cluster`, starts
in the control arm and crosses over to vaccination at one of `steps` times,
`first_step`, `first_step + step_length` and so on, drawn at random for each
cluster. Everyone in a cluster is vaccinated when it crosses over. Comparing
periods before and after crossover at the same calendar time needs an analysis
on calendar time, such as a [`CoxHazardRatio`](@ref) with entry times and
strata by cluster; see [`trial_data`](@ref).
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
vaccination.
"""
crossover_time(d::SteppedWedge, step::Integer) = d.first_step + (step - 1) * d.step_length

"""
    person_table(simulation; event = :infection, columns = ())

A table with one row per person in a simulated population, the input of
[`trial_data`](@ref) and [`test_negative_data`](@ref). Methods are defined in
package extensions for the simulators that support them.

With EpiBranch.jl loaded, `simulation` is the state `simulate` returns, and the
table has the columns `id`, `arm` (`missing` for people outside a trial),
`vaccinated`, `index` (`true` for the cases that started the outbreak) and
`event_time`: the time of infection, or with `event = :onset`, for example,
the time recorded under `:onset_time`, and `NaN` for people without one.
`columns` lists further attributes to add, such as `(:community,)`. Times are
kept as the simulation recorded them, not rounded to dates as in the line
list.
"""
function person_table end
