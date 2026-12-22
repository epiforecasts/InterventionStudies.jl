# Designs

One example of each trial design, simulated with [EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl). Each builds the design into a model with [`add_design`](@ref), simulates, gets the trial data with [`trial_data`](@ref) and estimates the effect with [`estimate_effect`](@ref). The estimates of a single simulated trial vary from run to run.

## Cluster-randomised trial

[`ClusterRandomised`](@ref) allocates whole clusters to an arm, here communities of 500 people with vaccine offered to 60% of the people in the intervention clusters. [`ClusterRiskRatio`](@ref) compares the risks of the clusters, so it allows for people in a cluster being correlated.

```@example designs
using EpiBranch, InterventionStudies, Distributions, StableRNGs

outbreak = ModelSpec(
    MixingProcess(; population = Population(fill(500, 20)), mixing_by = (:community,),
        rate = (a, b) -> a == b ? 3.0 / 500 : 0.0);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])
design = ClusterRandomised(; coverage = 0.6)
vaccine = when -> MassVaccination(; eligibility_time = when,
    all_or_nothing_efficacy = 0.8, leaky_efficacy = 1.0)
model = add_design(outbreak, design, vaccine)

seeds = [c * 500 + i for c in 0:19 for i in 1:5]
state = simulate(model; initial_cases = seeds, rng = StableRNG(1))
data = trial_data(state, design; end_of_follow_up = 1000.0)
estimate_effect(ClusterRiskRatio(), data)
```

The effect is that of offering the vaccine to a cluster, including the protection of people who were not vaccinated, so it is smaller than the efficacy of 0.8.

## Ring trial

[`RingTrial`](@ref) enrols the contacts of each case traced by the outbreak model as a ring, and gives the vaccine to the rings of one arm at once and to the others after a delay. Counting infections only before the delayed arm is vaccinated lets [`AttackRateRatio`](@ref) compare the arms.

```@example designs
design = RingTrial(; control_intervention_delay = 21.0)
outbreak = ModelSpec(BranchingProcess(Poisson(20.0), Exponential(10.0));
    attributes = [clinical_presentation(incubation_period = LogNormal(1.0, 0.4));
        transmission_traits(susceptibility = 0.08)],
    interventions = [ContactTracing(; probability = 1.0, delay = Exponential(1.0),
        eligibility = OnSymptomOnset(), action = FlagOnly(), depth = 1)])
model = add_design(outbreak, design,
    when -> RingVaccination(; leaky_efficacy = 0.7, dose_delay = when))

state = simulate(model; max_cases = 400, rng = StableRNG(1))
data = trial_data(state, design; count_from = 0.0, count_until = 21.0)
estimate_effect(AttackRateRatio(), arm_counts(data))
```

## Stepped-wedge trial

[`SteppedWedge`](@ref) gives every cluster the intervention, at a step that differs between clusters. The incidence changes over time, so [`CoxHazardRatio`](@ref) on calendar time with `entry` compares vaccinated and unvaccinated person-time at the same time.

```@example designs
outbreak = ModelSpec(
    HomogeneousProcess(; transmission_rate = 2.0, population_size = 10_000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(2.0), terminal = true)],
    attributes = groups(20; key = :community))
design = SteppedWedge(steps = 4, first_step = 3.0, step_length = 3.0)
vaccine = when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
model = add_design(outbreak, design, vaccine)

state = simulate(model; n_initial = 20, rng = StableRNG(1))
data = trial_data(state, design; end_of_follow_up = 200.0)
estimate_effect(CoxHazardRatio(entry = :entry), data)
```

## Adaptive trial

[`AdaptiveTrial`](@ref) enrols participants over time and updates the probability of allocation to the intervention from the cases so far, here by [`ThompsonAllocation`](@ref). The arms are then enrolled at different points of the epidemic, so the analysis uses [`CoxHazardRatio`](@ref) on calendar time, not pooled attack rates. [`simulate_trial`](@ref) simulates the trial and returns its data.

```@example designs
n = 6000
outbreak = ModelSpec(
    MixingProcess(; population = Population(n), rate = (a, b) -> 2.0 / 5.0 / n);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(5.0), terminal = true)])
design = AdaptiveTrial(; rule = ThompsonAllocation(), enrolment_rate = 15, enrolment_end = 60)
vaccine = when -> MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)

data = simulate_trial(StableRNG(1), outbreak, design, vaccine; end_of_follow_up = 200).data
estimate_effect(CoxHazardRatio(entry = :entry), data)
```
