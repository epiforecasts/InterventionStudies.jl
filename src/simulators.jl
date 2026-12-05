"""
    add_design(model, design, intervention)

Add `design` and its `intervention` to the transmission model `model` of a
simulator, so that each simulation of the returned model runs the study.

A simulator supports a design by supporting its [`allocation_unit`](@ref):
for each unit it calls [`assign`](@ref) once with a random number generator,
and for each person [`receives_intervention`](@ref) with the unit's allocation,
and it gives the
intervention to the people of a unit at the unit's intervention time. A
simulator that supports [`Individuals`](@ref), [`Clusters`](@ref) and
[`Rings`](@ref) runs every design built on them, including designs written
outside this package.

`intervention` is the simulator's own: this package says only who receives it
and when. With EpiBranch.jl loaded, `model` is an `EpiBranch.ModelSpec` and
every person gets the attributes `:arm` and `:intervention_time`.
`intervention` is any EpiBranch intervention, or a vector of them, added as it
is, which acts on one arm by reading these attributes, for instance through
its eligibility rule. It can also be a function that takes a `(rng,
individual)` callable returning each person's intervention time and builds the
intervention from it:

```julia
add_design(model, IndividuallyRandomised(),
    when -> MassVaccination(; eligibility_time = when, efficacy = 0.6))
```

For [`Rings`](@ref) that callable returns the delay from the ring's enrolment,
which is what `RingVaccination` takes as its `dose_delay`; the rings are the
contacts traced by a `ContactTracing` among the interventions.
"""
function add_design end

"""
    person_table(simulation, design = nothing; event = :infection, columns = ())

The study table of a simulation: one row per person in the simulated
population, the input of [`trial_data`](@ref) and [`test_negative_data`](@ref).
A simulator that supports [`add_design`](@ref) defines this method; one that
does not can still have its output analysed by writing the same table itself.

The table has the columns

- `id`: the person;
- `index`: `true` for the cases that started the outbreak, which analyses leave out;
- `event_time`: the time of the event that counts as a case (infection by
  default, or the event named by `event`), `NaN` for people without one;
- `vaccinated`: `true` for people vaccinated in the simulation, for
  observational designs such as the test-negative design;

and with a `design`

- `arm`: the person's arm as a string, `missing` for people outside the study;
- `intervention_time`: when the person receives the intervention, `Inf` for never;
- `eligible`: whether they receive it when their unit does;
- `cluster`: for designs allocated by [`Clusters`](@ref) or [`Rings`](@ref),
  the cluster or ring;
- `enrolment_time`: for designs allocated by [`Rings`](@ref), when the ring was
  enrolled.

`columns` lists further attributes of the simulated people to add.
"""
function person_table end
