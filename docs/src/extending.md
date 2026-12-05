# Extending InterventionStudies

Designs, simulators and estimators can each be added to InterventionStudies from outside the package. The interventions themselves belong to the simulator. A design says only who receives an intervention and when.

The functions a new component defines are public but not exported: call them qualified, as in `InterventionStudies.assign`. The test `test/test_outside.jl` checks that a design and a simulator written outside the package, in `test/testutils/`, reach it only through public names. They are also worked examples of what this guide describes.

## Designs

A design is a subtype of `AbstractDesign` with four methods:

- `allocation_unit(design)` gives the unit the design allocates: `Individuals()` for each person on their own, `Clusters(key)` for everyone sharing a value of the attribute `key` (a community or a household), or `Rings()` for the contacts traced from a detected case.
- `assign(design, rng)` draws the allocation of one unit, a named tuple `(arm, intervention_time)`. `arm` is a `Symbol`, and `intervention_time` is when the unit's members receive the intervention (`Inf` for never). For rings it is the delay from the ring's enrolment.
- `receives_intervention(design, allocation, rng)` draws whether one person receives the intervention when their unit does. The default is `true`. A design with coverage below one defines it, and can make coverage depend on the arm.
- `analysis_data(table, design; kwargs...)` turns the study table into the analysis data, with one row per participant and the columns `arm`, `time` and `event`, and others an estimator may need, such as `cluster`.

A design whose unit is one of the three above runs on every simulator that supports that unit, with no simulator code of its own. In `test/testutils/outside_design.jl`, clusters are randomised to high or low coverage of the intervention:

```julia
struct CoverageTrial <: AbstractDesign
    cluster::Symbol
    high::Float64
    low::Float64
    time::Float64
end

InterventionStudies.allocation_unit(d::CoverageTrial) = Clusters(d.cluster)
InterventionStudies.assign(d::CoverageTrial, rng) =
    (arm = rand(rng) < 0.5 ? :intervention : :control, intervention_time = d.time)
InterventionStudies.receives_intervention(d::CoverageTrial, allocation, rng) =
    rand(rng) < (allocation.arm === :intervention ? d.high : d.low)
InterventionStudies.analysis_data(table, d::CoverageTrial; kwargs...) =
    InterventionStudies.analysis_data(
        table, ClusterRandomised(; cluster = d.cluster, intervention_time = d.time); kwargs...)
```

## Simulators

A simulator can take part at two levels.

At the first, it writes the study table itself, with one row per person and the columns `person_table` lists: `id`, `index`, `event_time`, and for a study `arm`, `intervention_time`, `eligible`, `cluster` and `enrolment_time`. Any Tables.jl table will do, including a named tuple of vectors or a file read with CSV.jl. `trial_data(table, design)` and every analysis then work on it. Observational designs, such as the test-negative design, need only this level, because the study does not change the outbreak.

At the second, the simulator runs the study itself. It defines two methods:

- `add_design(model, design, intervention)` returns a model that runs the study. For each unit it calls `assign` once, and for each person `receives_intervention` with the allocation of their unit, then gives `intervention` to that person at their intervention time. It chooses how to allocate from `allocation_unit(design)` alone, and designs written later then run on it too. A unit it cannot simulate raises an `ArgumentError`.
- `person_table(simulation, design)` returns the study table of one simulation.

With both, `trial_data(simulation, design)` works on a simulation directly and leaves out the cases that started the outbreak. `test/testutils/outside_simulator.jl` is a complete simulator of this kind in under 70 lines. It infects people at a constant hazard, with no transmission, and supports individuals and clusters.

The EpiBranch.jl extension supports all three units. Its `intervention` is any EpiBranch intervention that reads the attributes `:arm` and `:intervention_time`, which `add_design` gives every person. It can also be a function that builds an intervention from a `(rng, individual)` callable returning the intervention time of each person. Rings are the contacts that a `ContactTracing` among the interventions traces, and `RingVaccination` takes the callable as its `dose_delay`.

## Estimators

An estimator is a subtype of `AbstractEstimator` with a method of `estimate_effect(estimator, data; level = 0.95)`. It returns a named tuple `(effect, lower, upper)`: the effect as one minus a ratio, intervention over control, and its interval. With that method it works with `operating_characteristics`, `z_statistic` and `permutation_test`.
