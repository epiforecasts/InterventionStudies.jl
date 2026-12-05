# False-positive rate of a stepped-wedge trial analysed with a Cox model, and
# with a permutation test, when each community has its own epidemic. Bellan et
# al. (2015, Lancet Infect Dis 15: 703-710) found that stepped-wedge trials
# analysed with Cox frailty models had false-positive rates up to 0.09 when
# trends in risk differed between clusters, while permutation tests kept the
# nominal rate. Their model, cluster hazards projected from Sierra Leone
# district incidence, is not rebuilt here; this checks the same mechanism with
# independent SIR epidemics in 20 communities of 500 and a vaccine with no
# effect. Run with `julia --project=../test stepped_wedge_false_positives.jl`.

using EpiBranch, InterventionStudies, DataFrames, Distributions, StableRNGs, Statistics

const K, M = 20, 500
outbreak = ModelSpec(
    MixingProcess(;
        population = Population(fill(M, K)), mixing_by = (:community,),
        rate = (a, b) -> a == b ? 2.0 / M : 0.0
    );
    progression = [
        Transition(:recovered; from = :infection, delay = Exponential(2.0), terminal = true),
    ]
)
design = SteppedWedge(steps = 4, first_step = 3.0, step_length = 3.0)
model = add_design(outbreak, design, when -> MassVaccination(; eligibility_time = when, efficacy = 0.0, mode = LeakyMode()))
cox = CoxHazardRatio(entry = :entry, cluster = :cluster)

rng = StableRNG(1)
n_trials = 200
cox_positive = permutation_positive = 0
for _ in 1:n_trials
    state = simulate(model; n_initial = 60, rng)
    table = person_table(state; columns = (:community, :crossover_time))
    data = trial_data(table, design; end_of_follow_up = 200.0, exclude = :index)
    estimate = estimate_effect(cox, data)
    global cox_positive += !(estimate.lower <= 0 <= estimate.upper)
    test = permutation_test(
        rng, table, design, cox; allocation = :crossover_time,
        n_permutations = 99, end_of_follow_up = 200.0, exclude = :index
    )
    global permutation_positive += test.p_value <= 0.05
end
println("False-positive rate over $n_trials trials with no vaccine effect:")
println("  Cox model, cluster-robust errors: $(cox_positive / n_trials)")
println("  Permutation test: $(permutation_positive / n_trials)")
