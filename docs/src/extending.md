# Extending InterventionStudies

Designs, simulators and estimators can each be added to InterventionStudies from outside the package. The package does not simulate outbreaks: transmission, infection from outside a population and the protection an intervention gives belong to the simulator. A design says only who receives an intervention and when. An analysis works on the study table from a simulation. A study that needs something the simulator cannot do needs it added to the simulator, which for the extension in this package is EpiBranch.jl. Two functions are exceptions for now: the method of `simulate_trial` for an `AdaptiveTrial` that takes a hazard, and `simulate_site_trial`. They simulate participants too few to change the epidemic, under a given hazard and a leaky vaccine. They take no new protection models and are to move onto the simulator. The method of `simulate_trial` that takes an EpiBranch model already runs the adaptive trial in the outbreak.

The functions a new component defines are public but not exported: call them qualified, as in `InterventionStudies.assign`. The test `test/test_outside.jl` checks that a design and a simulator written outside the package, in `test/testutils/`, reach it only through public names. Both are also worked examples for this guide.

## Designs

A design is a subtype of `AbstractDesign` with four methods:

- `allocation_unit(design)` gives the unit of allocation: `Individuals()` for each person on their own, `Clusters(key)` for everyone sharing a value of the attribute `key` (a community or a household), or `Rings()` for the contacts traced from a detected case.
- `assign(design, rng)` draws the allocation of one unit, a named tuple `(arm, intervention_time)`. `arm` is a `Symbol`, and `intervention_time` is the time at which the members of the unit receive the intervention (`Inf` for never). For rings it is the delay from enrolment. A design that allocates named units defines `assign(design, rng, unit)` instead, with `unit` the value of the cluster attribute or the id of the person.
- `receives_intervention(design, allocation, rng)` draws whether one person receives the intervention at the intervention time of their unit. The default is `true`. A design with coverage below one defines it, with coverage that may depend on the arm.
- `analysis_data(table, design; kwargs...)` turns the study table into the analysis data, with one row per participant and the columns `arm`, `time` and `event`, plus any column an estimator needs, such as `cluster`. The table has no index cases. A method must honour the keywords the package passes: `columns` names columns of the table to keep, `analysis_time` limits the analysis to the events up to that time and ends follow-up there, and `cluster` names the column with the cluster of each person. A method that takes `kwargs...` must act on them or pass them on, as `CoverageTrial` does below. Taking only `columns` fails with a `MethodError` in `arm_counts`, `group_sequential` and `permutation_test`.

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

At the first, it writes the study table itself, with one row per person and the columns listed under `person_table`: `id`, `index`, `event_time`, and for a study `arm`, `intervention_time`, `eligible`, `cluster` and `enrolment_time`. Any Tables.jl table will do, including a named tuple of vectors or a file read with CSV.jl. `trial_data(table, design)` and every analysis then work on it. Observational designs, such as the test-negative design, need only this level, because an observational study leaves the outbreak unchanged.

At the second, the simulator runs the study itself. It defines two methods:

- `add_design(model, design, intervention)` returns a model that runs the study. For each unit it calls `assign(design, rng, unit)` once, and for each person `receives_intervention` with the allocation of their unit, then gives `intervention` to that person at their intervention time. It reads only `allocation_unit(design)` to decide how to allocate. Designs written later run on it too. A unit it cannot simulate raises an `ArgumentError`. A simulator that passes each unit and each person a generator of their own, keyed by their id, lets two scenarios share the allocation of everyone outside the reach of a change. The EpiBranch.jl extension does this when a simulation runs on `EpiBranch.CommonRandomNumbers`.
- `person_table(simulation, design)` returns the study table of one simulation. To let `trial_data` keep further attributes of each person, it also takes a keyword `columns` naming them, and keeps a column the table already has as built. It must honour the keyword `event`, the event that counts as a case: a simulator that records only one event throws an error for another, and does not return the one it has. The table it returns has the column `index`, and `trial_data` and `arm_counts` drop those rows before the design sees it.

With both, `trial_data(simulation, design)` works on a simulation directly and leaves out the cases that started the outbreak. `test/testutils/outside_simulator.jl` is a complete simulator of this kind in under 70 lines. It infects people from outside at a constant hazard, with no transmission between them. It supports individuals and clusters.

A simulator that can stop a run and continue it with new interventions can also define `simulate_trial(rng, model, design::AdaptiveTrial, intervention; end_of_follow_up)` to run an adaptive trial inside its outbreaks, as the EpiBranch.jl extension does. The simulator handles infection from outside the trial; in EpiBranch.jl this is the `introductions` of a model, such as an `IntroductionHazard`.

The EpiBranch.jl extension supports all three units. Its `intervention` is any EpiBranch intervention that reads the attributes `:arm` and `:intervention_time`, which `add_design` gives every person. It can also be a function that builds an intervention from a `(rng, individual)` callable returning the intervention time of each person. Rings are the contacts traced by a `ContactTracing` among the interventions. For rings the callable returns the delay from enrolment, which `RingVaccination` takes as its `dose_delay`.

## Allocation rules

A rule for response-adaptive allocation is a subtype of `AbstractAllocationRule` with a method of `InterventionStudies.allocation_probability(rule, rng, summary)`. It returns the probability of allocating the next participants to the intervention arm. `summary` is a named tuple with `cases`, `participants` and `person_time`, each a named tuple `(intervention, control)`, and `day`, the day of the update. `RSIHRAllocation` and `NeymanAllocation` read the cases and participants as a binary outcome. `ThompsonAllocation` takes its posterior from an outcome model: `BinaryOutcome` reads the cases and participants, and `RateOutcome` the cases and person-time. A new outcome model is a subtype of `AbstractOutcomeModel` with a method of `InterventionStudies.arm_posterior(outcome, summary, arm)`, which returns the posterior distribution of a measure of risk in that arm, lower being better. A simulator that runs its own adaptive trial builds the summary and calls the same function.

## Test-negative studies

In `test_negative_data`, illness from other causes tests negative. It is drawn from an `AbstractOtherIllness`: `RecurrentIllness`, which can occur any number of times, or `ImmunisingIllness`, which occurs at most once in each person, each at a constant rate or a hazard for each day. A new kind, such as illness at a rate that differs with vaccination, subtypes it and defines `other_illness_times(illness, rng, person, vaccinated, start, stop)`, which returns the times of the illnesses of one person between `start` and `stop`. `vaccinated` is whether the person is vaccinated, as `test_negative_data` reads it, and `person` is their row of the table with all its columns. `rng` is a generator of that person alone: the illnesses of other people stay the same however many numbers the method draws.

`EpisodicIllness` lasts a given time and recurs. An illness that lasts also defines `other_illness_episodes(illness, rng, person, vaccinated, start, stop)`. It returns the illnesses of one person that overlap `start` to `stop` as `(onset, recovery)` pairs, drawn from the same generator. Without it, each time from `other_illness_times` is an illness that ends at its onset.

When illness leads to tests is an `AbstractTestTiming`: `TestAtOnset`, one test at the onset of each illness, or `DailyTesting`, a test on each day of illness. A new way, such as tests only on the second day of illness, subtypes it and defines `illness_tests(timing, rng, person, illnesses, seeks_care, stop)`. It returns the tests of one person up to `stop` as `(time, cause)` pairs, from their illnesses given as `(onset, recovery, cause)`, where `cause` is `true` for the infection under study. The illness from the infection under study ends at the time in the column that `infection_end_column(timing)` returns, as `DailyTesting` defines it. A timing that names no column gets `NaN` as the end, and a timing that needs the end stops with an error on `NaN`, as `DailyTesting` does. A timing that reads the start of infection from the row of the person defines `infection_start_column(timing)` in the same way. `test_negative_data` checks these columns as it does for a diagnostic test. A timing that wraps another one forwards `infection_start_column` and `infection_end_column` to it. Without them, `DailyTesting` stops with an error, and the columns are checked only when the test reads them. `seeks_care(cause)` draws whether one chance of a test of illness of that cause is taken. `rng` is a generator of that person alone for any other draw, kept apart from the one that draws their illnesses: a change of timing leaves the illnesses of everyone as they were.

Whether a test is positive is an `AbstractDiagnosticTest`: `CauseOfIllness`, positive for illness with the infection under study, or `InfectionAtTest`, positive while the person is infected whatever the cause of their illness. A new test, such as one that misses some infections, subtypes it and defines `tests_positive(test, rng, person, cause, time)`, which returns whether one test of the person at `time` is positive. `rng` is a generator of that person alone, used for all their tests. A test that reads the start or end of infection from the row of the person, as `InfectionAtTest` does, defines `infection_start_column(test)` or `infection_end_column(test)`, each returning the column it reads. `test_negative_data` then stops with an error when a person with an event time has no start of infection, or when a person with an event time or a start of infection has no finite end. Without these methods, a missing start of infection makes a test negative without any warning.

## Finding cases in a household study

`find_cases` draws which contacts of a case-ascertained household study are counted as cases, from an `AbstractCaseFinding`: `SymptomReports` for a clinical case definition with a sensitivity and a specificity, `HomeVisits` for specimens taken from every contact on scheduled days, or `TriggeredVisits` for a specimen taken from each contact who reports illness. A new way, such as serology at the end of follow-up, subtypes it and defines `find_case(method, rng, onset)`. `onset` is the time of illness of one contact since the start of follow-up, `NaN` if they are not infected. The method returns a named tuple `(case, visits)`: whether the contact is counted as a case, and the number of home visits made because of them. A way that visits every household also defines `scheduled_visits(method)`, the number of those visits. `rng` is a generator of that contact alone.

## Estimators

An estimator is a subtype of `AbstractEstimator` with a method of `estimate_effect(estimator, data; level = 0.95)`. It returns a named tuple `(effect, lower, upper)`: the effect as one minus a ratio, intervention over control, and its interval. With that method it works with `operating_characteristics`, `z_statistic` and `permutation_test`. With a method of `InterventionStudies.log_ratio_se(estimator, data)`, which returns the log of the ratio and its standard error, `InverseVarianceMeta` can also estimate it within strata and pool the estimates.

## Stopping rules

A sequential test on the score scale is a subtype of `AbstractScoreBoundary` with a method of `InterventionStudies.score_bounds(boundary, v)`. It returns the interval `(lower, upper)` of the score statistic within which a trial continues at the information `v`. `TriangularTest` and `OneSidedRepeatedTest` are the ones in the package. With that method `monitor` applies the boundary to the statistics of a trial, and `stopping_distribution` gives the probability of stopping at each look with each conclusion. `InterventionStudies.conclusion(boundary, z, v)` returns `:lower`, `:upper` or `:continue` for one look.

The stopping rule of a single-arm trial with a binary outcome is a subtype of `AbstractSingleArmRule` with two methods. `InterventionStudies.conclusion(rule, successes, n)` returns the conclusion the trial stops with after `n` outcomes, as a `Symbol` of its own choosing, or `:continue`. `InterventionStudies.maximum_size(rule)` returns the number of outcomes by which the trial has always stopped. `SingleArmFutility` and `ThreeConclusionRule` are the ones in the package. `monitor` and `stopping_distribution` work with any such rule.

## Citing works

A work newly cited in a docstring or a documentation page gets an entry in `docs/src/refs.bib`, built from the full text of the work, and is cited as `[Key](@citet)` in running text or `[Key](@cite)` in parentheses, with `Key` the key of its entry. The citation then links to its entry on the references page. Citations still in plain text get entries as the full texts of their works come in.
