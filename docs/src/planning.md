# Planning and analysing a study

This page goes from a design to its power, makes test-negative data, and sizes a trial. The simulated studies use [EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl), as on [the home page](index.md).

## Power by simulation

[`operating_characteristics`](@ref) runs a study many times, each time on a newly simulated outbreak, and reports the bias, root mean squared error, coverage and power of the estimate against the true efficacy. The block simulates the trial of the home page 20 times.

```@example planning
using EpiBranch, InterventionStudies, Distributions, StableRNGs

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
```

The estimates are close to unbiased and the trial rejects no effect in 95% of the simulated outbreaks, which is its power. Use many more than 20 simulations for a real calculation.

## Test-negative data

A test-negative study needs the people tested, not only the cases. [`test_negative_data`](@ref) draws illness from other causes for each person of a [`person_table`](@ref) and returns one row per test, with a positive test for illness with the infection. The block vaccinates half of a population and analyses the tests.

```@example planning
vaccinated = ModelSpec(outbreak; interventions = [MassVaccination(; eligibility_time = 0.0,
    coverage = 0.5, leaky_efficacy = 0.6)])
table = person_table(simulate(vaccinated; n_initial = 10, rng = StableRNG(1)))
tnd = test_negative_data(StableRNG(2), table; other_illness = 0.005, stop = 100.0,
    exclude = :index)
estimate_effect(TestNegativeOddsRatio(), tnd)
```

The odds ratio gives an efficacy of 0.49 (95% interval 0.41 to 0.56), below the hazard reduction of 0.6 that the simulation used, because most people in this outbreak are infected. [`cohort_data`](@ref) turns the same tests into a cohort study, and [`match_test_negatives`](@ref) pairs each case with test-negatives of its stratum, as [the conditional logistic page](conditional_logistic.md) does.

## Sample size

[`cluster_sample_size`](@ref) gives the clusters needed in each arm of a cluster-randomised trial from the risks in the two arms, the cluster size and the intracluster correlation.

```@example planning
cluster_sample_size(0.1, 0.04; cluster_size = 50, icc = 0.02)
```

This is 12 clusters in each arm. [`cluster_power`](@ref) is its inverse. For a trial that stops after a number of cases, [`cases_needed`](@ref) gives the cases for an exact test to reject an efficacy of 0.3 or less when the efficacy is 0.6.

```@example planning
cases_needed(0.6; null_efficacy = 0.3)
```

This is 154 cases. [`group_sequential`](@ref) and [`stopping_distribution`](@ref) plan a trial that can stop early.
