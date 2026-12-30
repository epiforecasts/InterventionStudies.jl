# Extending InterventionStudies

Designs, simulators and estimators can each be added to InterventionStudies from outside the package. The package does not simulate outbreaks. The simulator handles transmission, infection from outside a population and the protection an intervention gives. A design says only who receives an intervention and when, and an analysis works on the study table from a simulation. If a study needs something the simulator cannot do, it has to be added to the simulator, which for the extension in this package is EpiBranch.jl. The method of `simulate_trial` that takes an EpiBranch model runs the adaptive trial in the outbreak.

The functions a new component defines are public but not exported: call them qualified, as in `InterventionStudies.assign`. The test `test/test_outside.jl` checks that one component of each kind in this guide, written outside the package in `test/testutils/`, reaches it only through public names. The design and the simulator are also worked examples for this guide.

## Designs

A design is a subtype of `AbstractDesign` with four methods:

- `allocation_unit(design)` gives the unit of allocation: `Individuals()` for each person on their own, `Clusters(key)` for everyone sharing a value of the attribute `key` (a community or a household), or `Rings()` for the contacts traced from a detected case.
- `assign(design, rng)` draws the allocation of one unit, a named tuple `(arm, intervention_time)`. `arm` is a `Symbol`, and `intervention_time` is the time at which the members of the unit receive the intervention (`Inf` for never). For rings it is the delay from enrolment. A design that allocates named units defines `assign(design, rng, unit)` instead, with `unit` the value of the cluster attribute, the id of the person, or for rings the id of the case the ring forms around.
- `receives_intervention(design, allocation, rng)` draws whether one person receives the intervention at the intervention time of their unit. The default is `true`. A design with coverage below one defines it, with coverage that may depend on the arm.
- `analysis_data(table, design; kwargs...)` turns the study table into the analysis data, with one row per participant and the columns `arm`, `time` and `event`, plus any column an estimator needs, such as `cluster`. The table has no index cases. A method must honour the keywords the package passes: `columns` names columns of the table to keep, `analysis_time` limits the analysis to the events up to that time and ends follow-up there. A method for a design used with `permutation_test` must also honour `cluster`, the name of the column with the cluster of each person. A method that takes `kwargs...` must act on them or pass them on, as `CoverageTrial` does below.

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

Test a design with `check_analysis_data(table, design, analysis_times; kwargs...)` on a study table with cases after the earliest analysis time. It throws an `ArgumentError` if the data at an analysis time hold later follow-up, or if the method ignores `columns` or, for a design with clusters, `cluster`:

```julia
using InterventionStudies, DataFrames

people = DataFrame(arm = repeat(["intervention", "control"], 50), event_time = 1.0:100.0, cluster = repeat(1:10, 10), eligible = true)
check_analysis_data(people, CoverageTrial(:cluster, 0.9, 0.3, 0.0), [10.0, 50.0]; end_of_follow_up = 80.0)
```

## Simulators

A simulator can take part at two levels.

At the first, it writes the study table itself, with one row per person and the columns listed under `person_table`: `id`, `index`, `event_time`, and for a study `arm`, `intervention_time`, `eligible`, `cluster` and `enrolment_time`. Any Tables.jl table will do, including a named tuple of vectors or a file read with CSV.jl. `trial_data(table, design)` and every analysis then work on it. Observational designs, such as the test-negative design, need only this level, because an observational study leaves the outbreak unchanged.

At the second, the simulator runs the study itself. It defines two methods:

- `add_design(model, design, intervention)` returns a model that runs the study. For each unit it calls `assign(design, rng, unit)` once, and for each person `receives_intervention` with the allocation of their unit, then gives `intervention` to that person at their intervention time. It reads only `allocation_unit(design)` to decide how to allocate. Designs written later run on it too. A unit it cannot simulate raises an `ArgumentError`. A simulator that passes each unit and each person a generator of their own, keyed by their id, lets two scenarios share the allocation of everyone outside the reach of a change. The EpiBranch.jl extension does this when a simulation runs on `EpiBranch.CommonRandomNumbers`.
- `person_table(simulation, design)` returns the study table of one simulation. To let `trial_data` keep further attributes of each person, it also takes a keyword `columns` naming them, and keeps a column the table already has as built. It must honour the keyword `event`, the event that counts as a case: a simulator that records only one event throws an error for another. The table has the column `index`. `trial_data` and `arm_counts` drop those rows.

With both, `trial_data(simulation, design)` works on a simulation directly and leaves out the cases that started the outbreak. `test/testutils/outside_simulator.jl` is a complete simulator of this kind in under 70 lines. It infects people from outside at a constant hazard, with no transmission between them. It supports individuals and clusters.

A simulator that can stop a run and continue it with new interventions can also define `simulate_trial(rng, model, design::AdaptiveTrial, intervention; end_of_follow_up, event = :infection, kwargs...)` to run an adaptive trial inside its outbreaks, as the EpiBranch.jl extension does. The simulator handles infection from outside the trial; in EpiBranch.jl this is the `introductions` of a model, such as an `IntroductionHazard`.

The EpiBranch.jl extension supports all three units. Its `intervention` is any EpiBranch intervention that reads the attributes `:arm` and `:intervention_time`, which `add_design` gives every person for `Individuals` and `Clusters` only. It can also be a function that builds an intervention from a `(rng, individual)` callable returning the intervention time of each person. A ring design needs such a function, and `add_design` raises an `ArgumentError` otherwise. Rings are the contacts traced by a `ContactTracing` among the interventions. For rings the callable returns the delay from enrolment, which `RingVaccination` takes as its `dose_delay`.

## Other components

Each is a subtype of the supertype named, with the methods listed. `test/testutils/` has an example of each.

| Supertype | Methods to define | Example file |
|---|---|---|
| [`AbstractAllocationRule`](@ref) | `allocation_probability(rule, rng, summary)` | `outside_allocation_rule.jl` |
| [`AbstractOutcomeModel`](@ref) | `arm_posterior(outcome, summary, arm)` | `outside_outcome_model.jl` |
| [`AbstractEstimator`](@ref) | `estimate_effect(estimator, data; level)`; optionally `log_ratio_se(estimator, data)`, for `InverseVarianceMeta` | `outside_estimator.jl` |
| [`AbstractScoreBoundary`](@ref) | `score_bounds(boundary, v)` | `outside_score_boundary.jl` |
| [`AbstractSingleArmRule`](@ref) | `conclusion(rule, successes, n)`, `maximum_size(rule)` | `outside_single_arm_rule.jl` |
| [`AbstractSpending`](@ref) | `alpha_spent(spending, t, alpha)` | `outside_spending.jl` |
| [`AbstractOtherIllness`](@ref) | `other_illness_times(illness, rng, person, vaccinated, start, stop)`; for an illness that lasts also `other_illness_episodes` | `outside_illness.jl` |
| [`AbstractTestTiming`](@ref) | `illness_tests(timing, rng, person, illnesses, seeks_care, stop)`; optionally `infection_start_column`, `infection_end_column` | `outside_timing.jl` |
| [`AbstractDiagnosticTest`](@ref) | `tests_positive(test, rng, person, cause, time)`; optionally `infection_start_column`, `infection_end_column` | `outside_diagnostic_test.jl` |
| [`AbstractCaseFinding`](@ref) | `find_case(method, rng, onset)`, `scheduled_visits(method)` | `outside_case_finding.jl` |

An allocation rule must return a probability between 0 and 1. `simulate_trial` throws an `ArgumentError` for any other value, including `NaN`, so check the value in the tests of a new rule.

## Citing works

A work newly cited in a docstring or a documentation page gets an entry in `docs/src/refs.bib`, built from the full text of the work, and is cited as `[Key](@citet)` in running text or `[Key](@cite)` in parentheses, with `Key` the key of its entry. The citation then links to its entry on the references page. Citations still in plain text get entries as the full texts of their works come in.
