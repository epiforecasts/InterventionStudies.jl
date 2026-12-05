# Number of trial sites, after Madewell et al. (2021), Clin Trials 18(5):
# 630-638, with EpiBranch.jl. Run with `julia --project=../test
# madewell2021_sites.jl` from this folder.
#
# Madewell et al. simulated epidemics at 100 sites with the GLEAM model, drew
# the cases of an individually randomised trial of 15,000 participants as
# binomial draws from the attack rate at each site, with 20% of infections
# symptomatic, and called a trial successful if it had at least 60 cases in a
# year. Splitting the participants equally among the k sites ranked highest,
# the probability of success peaked at about 8 to 11 sites.
#
# GLEAM is not rebuilt here. The sites are 30 communities of 5,000 people,
# each with its own reproduction number, drawn uniformly from 0.8 to 1.8, and
# linked by a little mixing between them, so that epidemics start at different
# times. One set of 100 simulated epidemics serves as the forecast ensemble for
# ranking the sites, and a second set of 200 as the epidemics the trial meets.
# The trial starts on day 250, when most epidemics are waning, and follows
# participants for a year.

using EpiBranch, InterventionStudies, Distributions, StableRNGs, Statistics

const SITES = 30
const M = 5000
const R0 = rand(StableRNG(1), Uniform(0.8, 1.8), SITES)
const BETWEEN = 0.0005

outbreak = ModelSpec(
    MixingProcess(;
        population = Population(fill(M, SITES)), mixing_by = (:community,),
        rate = (a, b) -> (a == b ? R0[only(a)] : BETWEEN) / 5.0 / M
    );
    progression = [
        Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
    ]
)

function scenarios(seeds)
    return map(seeds) do seed
        state = simulate(outbreak; n_initial = 5, rng = StableRNG(seed))
        site_hazards(person_table(state; columns = (:community,)); site = :community, exclude = :index)
    end
end

forecasts = scenarios(1:100)
outcomes = scenarios(101:300)
start, follow_up = 250, 365
ranked = rank_sites(forecasts, start, follow_up)

# Infections are symptomatic, and count as cases, with probability 0.2.
rng = StableRNG(2)
println("Sites | probability of at least 60 cases")
for k in (1, 2, 4, 6, 8, 10, 12, 15, 20, 30)
    participants = Dict(site => 15_000 ÷ k for site in ranked[1:k])
    success = mean(outcomes) do hazards
        counts = simulate_site_trial(rng, hazards, participants; start, follow_up, efficacy = 0.0)
        rand(rng, Binomial(counts.cases_control + counts.cases_intervention, 0.2)) >= 60
    end
    println(rpad(k, 6), "| ", round(success, digits = 3))
end
