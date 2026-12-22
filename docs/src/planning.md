# Planning and analysing a study

This page covers analysing a table of your own, power by simulation, test-negative data and sample sizes. The simulated studies use [EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl), as on [the home page](index.md).

## Analysing your own table

A study needs only a table with one row per person, from a file or any other source that Tables.jl reads. For an individually randomised trial the columns are `arm` (`"intervention"` or `"control"`) and `event_time`, the time of the case, `NaN` for a person without one. [`trial_data`](@ref) turns the table into analysis data with follow-up to `end_of_follow_up`, and [`estimate_effect`](@ref) gives the efficacy, one minus the ratio of intervention to control, with its interval.

```@example planning
using EpiBranch, InterventionStudies, Distributions, StableRNGs, DataFrames

rng = StableRNG(1)
arm = repeat(["intervention", "control"]; outer = 200)
event_time = [rand(rng) < (a == "control" ? 0.2 : 0.08) ? 10 + 80 * rand(rng) : NaN for a in arm]
table = DataFrame(; arm, event_time)

data = trial_data(table, IndividuallyRandomised(); end_of_follow_up = 100.0)
arm_counts(data)
```

```@example planning
estimate_effect(CoxHazardRatio(), data)
```

Other designs read further columns, such as the cluster of each person. [`InterventionStudies.analysis_data`](@ref) lists them for each design.

## Power by simulation

[`operating_characteristics`](@ref) runs a study many times, each time on a newly simulated outbreak, and reports the bias, root mean squared error, coverage and power of the estimate against the true efficacy.

```@example planning
outbreak = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])
design = IndividuallyRandomised()
vaccine = when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
model = add_design(outbreak, design, vaccine)

oc = operating_characteristics(20; truth = 0.6, rng = StableRNG(3)) do rng
    state = simulate(model; n_initial = 10, rng)
    estimate_effect(CoxHazardRatio(), trial_data(state, design; end_of_follow_up = 100.0))
end
oc
```

## Test-negative data

A test-negative study needs the people tested, not only the cases. [`test_negative_data`](@ref) draws illness from other causes for each person of a [`person_table`](@ref) and returns one row per test, with a positive test for illness with the infection.

```@example planning
vaccinated = ModelSpec(outbreak; interventions = [MassVaccination(; eligibility_time = 0.0,
    coverage = 0.5, leaky_efficacy = 0.6)])
table = person_table(simulate(vaccinated; n_initial = 10, rng = StableRNG(1)))
tnd = test_negative_data(StableRNG(2), table; other_illness = 0.005, end_of_follow_up = 100.0,
    exclude = :index)
estimate_effect(TestNegativeOddsRatio(), tnd)
```

The efficacy from the odds ratio is below the hazard reduction of 0.6, because most people in this outbreak are infected. [`cohort_data`](@ref) turns the same tests into a cohort study, and [`match_test_negatives`](@ref) pairs each case with test-negatives of its stratum, as [the conditional logistic page](conditional_logistic.md) does.

## Sample size

[`cluster_sample_size`](@ref) gives the clusters needed in each arm of a cluster-randomised trial from the risks in the two arms, the cluster size and the intracluster correlation.

```@example planning
cluster_sample_size(0.1, 0.04; cluster_size = 50, icc = 0.02)
```

[`cluster_power`](@ref) does the reverse. For a trial that stops after a number of cases, [`cases_needed`](@ref) gives the cases for an exact test to reject an efficacy of 0.3 or less when the efficacy is 0.6.

```@example planning
cases_needed(0.6; null_efficacy = 0.3)
```

[`group_sequential`](@ref) and [`stopping_distribution`](@ref) plan a trial that can stop early.
