# InterventionStudies.jl

Estimation of the effects of interventions against infectious diseases from trials and observational studies in simulated outbreaks.

The functions take a table with one row per person in the study population, such as the study table of an [EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl) simulation. With EpiBranch.jl, `add_design` adds a design to a model: each person is allocated to an arm, and any EpiBranch intervention (vaccination, isolation, contact tracing or one of your own) can be given to one arm only, or to the arms at different times.

## Designs

- `IndividuallyRandomised`: a two-arm trial randomised by person, with the control arm receiving the intervention never or after a delay.
- `ClusterRandomised`: a two-arm trial randomised by community or household, with coverage below one so that direct, indirect, total and overall effects can be estimated.
- `RingTrial`: rings of contacts enrolled when a case is detected and randomised to immediate or delayed intervention, each followed from its own enrolment. With EpiBranch.jl the rings are found by contact tracing, among the contacts of a branching process or the members of a household.
- `SteppedWedge`: clusters cross over from control to the intervention at randomised steps, analysed on calendar time.
- `AdaptiveTrial`: continuous enrolment with allocation that is fixed or adapts to the results so far (`ThompsonAllocation`), simulated with `simulate_trial` inside an EpiBranch outbreak, where vaccinating participants can change the outbreak, or under an external force of infection, such as the daily hazard of a simulated outbreak from `infection_hazard`.
- Trials at several sites: `site_hazards` gives the daily hazard at each site of a simulated outbreak, `rank_sites` orders sites by their risk over an ensemble of epidemics, and `simulate_site_trial` draws the cases of a trial run across sites.
- Observational studies: `test_negative_data` builds the data of a test-negative study, and `case_ascertained_data` those of a case-ascertained household study, from the study table.

## Estimators

- `AttackRateRatio`: one minus the ratio of attack rates in the two arms. Correct for an all-or-nothing vaccine.
- `CumulativeHazardRatio`: one minus the ratio of cumulative hazards. Correct for a leaky vaccine.
- `CoxHazardRatio`: one minus the hazard ratio from a Cox model, optionally stratified (by community, for instance), with standard errors robust to clustering or with a log-normal or gamma frailty shared within each cluster. Correct for a leaky vaccine when both arms face the same force of infection.
- `ClusterRiskRatio`: one minus the ratio of mean risks per cluster, the cluster-level analysis of a cluster-randomised trial.
- `TestNegativeOddsRatio`: one minus the odds ratio of vaccination among people testing positive over those testing negative, for test-negative studies built with `test_negative_data`.

`operating_characteristics` gives the bias, coverage and power of an estimator over simulated trials. `group_sequential` monitors a trial with interim analyses and stops it when a boundary is crossed. `sequential_boundaries` gives the stopping boundaries, from an O'Brien-Fleming or Pocock spending function, and `crossing_probability` the type I error of any set of boundaries. `cluster_sample_size` and `intracluster_correlation` give the number of clusters a trial needs, and `permutation_test` tests for an effect by re-randomising clusters.

The folder `reproductions` reruns published simulation studies of outbreak trials.

## Extending

New designs, simulators and estimators can be written outside the package; see [the extending guide](docs/src/extending.md). Another simulator can take part by writing the study table, with one row per person, or by defining `add_design` and `person_table`, as the EpiBranch.jl extension does.

## Installation

The package is not yet registered. Install it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/epiforecasts/InterventionStudies.jl")
```

## Example

A trial in a closed population of 3000, randomised 1:1, with a leaky vaccine of efficacy 0.6 given to the intervention arm at the start, simulated with EpiBranch.jl and analysed with a Cox model over 100 days of follow-up:

```julia
using EpiBranch, InterventionStudies, Distributions, StableRNGs

outbreak = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])
design = IndividuallyRandomised()
vaccine = when -> MassVaccination(; eligibility_time = when, efficacy = 0.6, mode = LeakyMode())
model = add_design(outbreak, design, vaccine)

state = simulate(model; n_initial = 10, rng = StableRNG(1))
data = trial_data(state, design; end_of_follow_up = 100.0)
estimate_effect(CoxHazardRatio(), data)
```

## Licence

MIT
