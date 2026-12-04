# InterventionStudies.jl

Estimation of vaccine efficacy from trials and other intervention studies in simulated outbreaks.

The functions take a table with one row per person in the study population, such as the line list of an [EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl) simulation.

## Estimators

- `AttackRateRatio`: one minus the ratio of attack rates in the two arms. Correct for an all-or-nothing vaccine.
- `CumulativeHazardRatio`: one minus the ratio of cumulative hazards. Correct for a leaky vaccine.

## Installation

The package is not yet registered. Install it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/epiforecasts/InterventionStudies.jl")
```

## Example

A trial in a closed population of 3000, randomised 1:1, with a leaky vaccine of efficacy 0.6 given to the vaccine arm at the start:

```julia
using EpiBranch, InterventionStudies, Distributions, StableRNGs

randomise = (rng, ind) -> (ind.state[:arm] = rand(rng) < 0.5 ? :vaccine : :control)
vaccinate_arm = MassVaccination(efficacy = 0.6,
    eligibility_time = (rng, ind) -> ind.state[:arm] == :vaccine ? 0.0 : Inf)
model = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)],
    attributes = randomise, interventions = [vaccinate_arm])

state = simulate(model; n_initial = 10, rng = StableRNG(1))
counts = arm_counts(linelist(state; infected_only = false); exclude = :index)
estimate_efficacy(CumulativeHazardRatio(), counts)
```

## Licence

MIT
