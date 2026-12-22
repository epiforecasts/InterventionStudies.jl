# InterventionStudies.jl <img src="docs/src/assets/logo-dark.svg" align="right" height="139" alt="InterventionStudies.jl logo" />

InterventionStudies.jl analyses trials and observational studies of interventions against infectious diseases, and measures the bias, interval coverage and power of an analysis over many outbreaks simulated with the study in place.

- The designs are individually and cluster-randomised trials, ring, stepped-wedge and adaptive trials, test-negative studies, cohort studies of tested cases and case-ascertained household studies.
- The analyses include ratios of attack rates and of cumulative hazards, Cox models with strata, cluster-level and test-negative estimators, and permutation tests.
- For planning a study there are group-sequential stopping boundaries, sequential tests on the score scale, stopping rules for single-arm trials, cluster sample sizes, and the daily infection hazard at each site for choosing trial sites.
- [EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl) builds a design into its model directly. Any other model can supply a table with one row per person. New simulators, designs and estimators can be written outside the package, as [the extending guide](docs/src/extending.md) describes.

The documentation is at <https://epiforecasts.io/InterventionStudies.jl/dev/>.

## Installation

The package is not yet registered. Install it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/epiforecasts/InterventionStudies.jl")
```

## Example

A trial in a closed population of 3000, randomised 1:1, with a leaky vaccine of efficacy 0.6 given to the intervention arm at the start, simulated with EpiBranch.jl and analysed with a Cox model over 100 days of follow-up. The result is the estimated efficacy with its 95% interval.

```julia
using EpiBranch, InterventionStudies, Distributions, StableRNGs

outbreak = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])
design = IndividuallyRandomised()
vaccine = when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
model = add_design(outbreak, design, vaccine)

state = simulate(model; n_initial = 10, rng = StableRNG(2))
data = trial_data(state, design; end_of_follow_up = 100.0)
estimate_effect(CoxHazardRatio(), data)
```

This gives an efficacy of 0.63 (95% interval 0.58 to 0.67).

## Licence

MIT
