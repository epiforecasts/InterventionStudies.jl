"""
    AbstractDesign

Supertype of study designs. A design says who is allocated to which arm and
when each arm receives the intervention.
"""
abstract type AbstractDesign end

"""
    IndividuallyRandomised(; allocation = 0.5, intervention_time = 0.0,
                           control_intervention_time = Inf)

A two-arm trial randomised by person. Each participant is allocated to the
intervention arm with probability `allocation` and to the control arm
otherwise. The intervention arm receives the intervention at
`intervention_time`, and the control arm at `control_intervention_time`:
`Inf` for never, a finite time for deferred intervention, which ends the
comparison between the arms.
"""
struct IndividuallyRandomised <: AbstractDesign
    allocation::Float64
    intervention_time::Float64
    control_intervention_time::Float64
    function IndividuallyRandomised(allocation, intervention_time, control_intervention_time)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        control_intervention_time > intervention_time || throw(
            ArgumentError("control_intervention_time must be after intervention_time")
        )
        return new(allocation, intervention_time, control_intervention_time)
    end
end

IndividuallyRandomised(;
    allocation::Real = 0.5, intervention_time::Real = 0.0,
    control_intervention_time::Real = Inf
) = IndividuallyRandomised(allocation, intervention_time, control_intervention_time)

"""
    add_design(model, design, intervention)

Add the allocation of `design` and its intervention to a transmission model,
so that simulations of the model include the study.

Methods are defined in package extensions for the simulators that support
them. With EpiBranch.jl loaded, `model` is an `EpiBranch.ModelSpec`. Each
person gets the attributes `:arm` (`:intervention` or `:control`) and
`:intervention_time`, the time at which they receive the intervention under
the design (`Inf` for never).

`intervention` is any EpiBranch intervention, or a vector of them, added to
the model as it is; to act on one arm only, it reads `:arm` or
`:intervention_time`, for instance through its eligibility rule. It can also
be a function that takes a `(rng, individual)` callable returning each
person's intervention time and builds the intervention from it:

```julia
add_design(model, design, when -> MassVaccination(; eligibility_time = when, efficacy = 0.6))
```
"""
function add_design end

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

"""
    RingTrial(; ring = :ring, enrolment = :enrolment_time, allocation = 0.5,
              intervention_delay = 0.0, control_intervention_delay = 21.0)

A ring trial with immediate against delayed intervention, as in the ring
vaccination trial Ebola ça Suffit. Each ring, the contacts (and possibly contacts of contacts)
of a detected case, is enrolled when that case is detected and allocated to
immediate intervention with probability `allocation`. Rings allocated to
immediate intervention receive it `intervention_delay` after enrolment, the
others `control_intervention_delay` after it. `ring` and `enrolment` name the
attributes that hold each person's ring and its enrolment time.

Rings are enrolled at different times, so follow-up is counted from each ring's
own enrolment; see [`trial_data`](@ref). The arms are labelled `"intervention"`
(immediate) and `"control"` (delayed).
"""
struct RingTrial <: AbstractDesign
    ring::Symbol
    enrolment::Symbol
    allocation::Float64
    intervention_delay::Float64
    control_intervention_delay::Float64
    function RingTrial(ring, enrolment, allocation, intervention_delay, control_intervention_delay)
        0 < allocation < 1 ||
            throw(ArgumentError("allocation must be between 0 and 1"))
        intervention_delay >= 0 ||
            throw(ArgumentError("intervention_delay must not be negative"))
        control_intervention_delay > intervention_delay || throw(
            ArgumentError("control_intervention_delay must be longer than intervention_delay")
        )
        return new(ring, enrolment, allocation, intervention_delay, control_intervention_delay)
    end
end

RingTrial(;
    ring::Symbol = :ring, enrolment::Symbol = :enrolment_time, allocation::Real = 0.5,
    intervention_delay::Real = 0.0, control_intervention_delay::Real = 21.0
) = RingTrial(ring, enrolment, allocation, intervention_delay, control_intervention_delay)

"""
    SteppedWedge(; cluster = :community, steps, first_step = 0.0, step_length)

A stepped-wedge trial: every cluster, named by the attribute `cluster`, starts
in the control arm and crosses over to the intervention at one of `steps` times,
`first_step`, `first_step + step_length` and so on, drawn at random for each
cluster. Everyone in a cluster receives the intervention when it crosses over. Comparing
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
the intervention.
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
