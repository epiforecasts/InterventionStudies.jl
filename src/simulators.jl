"""
    add_design(model, design, intervention)

Add `design` and its `intervention` to the transmission model `model` of a
simulator. Each simulation of the returned model runs the study.

A simulator supports a design through its [`allocation_unit`](@ref). It calls
[`assign`](@ref) once for each unit and [`receives_intervention`](@ref) once
for each person, then gives the intervention to each person who receives it
at the intervention time of their unit. A simulator that supports
[`Individuals`](@ref), [`Clusters`](@ref) and [`Rings`](@ref) runs every
design built on them, including designs written outside this package.

`intervention` belongs to the simulator. The design decides only who receives
it and when. With EpiBranch.jl loaded, `model` is an `EpiBranch.ModelSpec`.
For [`Individuals`](@ref) and [`Clusters`](@ref) every person gets the
attributes `:arm` and `:intervention_time`, and `intervention` can be an
EpiBranch intervention, or a vector of them, that acts on one arm by reading
these attributes, for instance in its eligibility rule. `intervention` can
also be a function that builds the intervention from a `(rng, individual)`
callable returning the intervention time of each person:

```julia
add_design(model, IndividuallyRandomised(),
    when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6))
```

[`Rings`](@ref) set no such attributes. For them `intervention` must be such a
function, and `add_design` raises an `ArgumentError` otherwise. The callable returns the
delay from enrolment, the `dose_delay` of a `RingVaccination`. The rings are
the contacts traced by a `ContactTracing` among the interventions of `model`.
"""
function add_design end

"""
    person_table(simulation, design = nothing; event = :infection, columns = ())

The study table of a simulation, with one row per person in the simulated
population: the input of [`trial_data`](@ref) and
[`test_negative_data`](@ref). A simulator that supports [`add_design`](@ref)
defines this method. Output from any other simulator can be analysed once it
is written as the same table.

The table has the columns

- `id`: the person;
- `index`: `true` for the cases that started the outbreak and for arrivals from
  `IntroducedCases`, both of which analyses exclude;
- `event_time`: the time of the event that counts as a case (infection by
  default, or the event named by `event`), `NaN` for people without one,
  including people whose infection was stopped before the event;
- `vaccinated`: `true` for people given a dose under any label in the simulation, for
  observational designs such as the test-negative design;
- `infection_time`: the time of infection, `NaN` for people never infected;
- `recovery_time`: the end of infection, by recovery or death or at the time
  an intervention stopped the infection, `NaN` for people never infected and
  `Inf` for a case that reaches no terminal step and is not stopped, which
  [`DailyTesting`](@ref) and [`InfectionAtTest`](@ref) refuse;

and with a `design`

- `arm`: the arm as a string, `missing` or `"not_enrolled"` for people outside the study;
- `intervention_time`: when the person receives the intervention, `Inf` for never;
- `eligible`: whether they receive it at the intervention time of their unit;
- `cluster`: for designs allocated by [`Clusters`](@ref) or [`Rings`](@ref),
  the cluster or ring;
- `enrolment_time`: for designs allocated by [`Rings`](@ref), when the ring was
  enrolled.

`design` must be the design the simulation was built with. Any other design,
or a simulation built without one, raises an `ArgumentError`.

`columns` lists further attributes of the simulated people to add. A column
the table already has is kept as built. A method must honour `event`: one
that cannot give the event named throws an error instead of giving another.

For a network model, building the table creates in `simulation` the people not yet reached by the outbreak. Without `EpiBranch.CommonRandomNumbers` this changes how a paused run continues.
"""
function person_table end
