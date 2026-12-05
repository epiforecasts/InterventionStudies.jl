# Reproduction of the baseline ring vaccination trial of Hitchings, Grais and
# Lipsitch (2017), PLoS Negl Trop Dis 11(3): e0005470, with EpiBranch.jl.
# Run with `julia --project=../test hitchings2017.jl` from this folder.
#
# Model, from Table 1 and the S1 Appendix of the paper: each ring is 50 people
# around one index case, mixing homogeneously with no infection from outside.
# Latent and infectious periods are gamma (means 9.31 and 7.41 days, variances
# 27.92 and 10.49). Infectious people are detected with probability 0.2 a day,
# and detection ends their infectiousness. Rings are randomised to vaccination
# on day 1 or day 22 after enrolment, with a leaky vaccine whose efficacy rises
# linearly to 0.7 over 6 days. Cases count if detected with symptom onset
# between days 16 and 37 after enrolment. The transmission rate per pair is
# Reff / m / 2.94.
#
# Each ring is a household of 51 in a HouseholdProcess, seeded with one index
# case. A ring is enrolled when the first of its cases is detected, and its
# members are found by tracing that case. This is what the published code
# does; the S1 Appendix instead enrols a ring only when its index case is
# detected. The tracing records enrolment and nothing else: detection of ring
# members stays at 0.2 a day after they are traced.
#
# The paper steps in days: each day infectious people infect, then are detected
# with probability 0.2. Here transmission is in continuous time, latent and
# infectious periods are whole days, and a case is detected k days after onset
# with probability 0.8^(k - 1) 0.2, if that is no later than the end of its
# infectious period. Detection is placed just before the end of day k, so that
# a case detected on its last infectious day still counts as detected. The
# linear ramp of the vaccine is replaced by full protection from its midpoint,
# 4 days after vaccination. Symptom onset is the start of infectiousness.

using EpiBranch, InterventionStudies, DataFrames, Distributions, StableRNGs, Statistics

const M = 50
const REFF = 0.61
const VE = 0.7
const LATENT = Gamma(9.31^2 / 27.92, 27.92 / 9.31)
const INFECTIOUS = Gamma(7.41^2 / 10.49, 10.49 / 7.41)
const DESIGN = RingTrial(intervention_delay = 1.0, control_intervention_delay = 22.0)

# A trace action that records enrolment in the trial and changes nothing
# else for the person traced.
struct Enrol <: EpiBranch.TraceAction end
EpiBranch.apply_trace!(::Enrol, contact, state, trace_time, rng) =
    (contact.state[:traced] = true; nothing)

function ring_model(n_rings)
    whole_days(rng, d) = float(ceil(rand(rng, d)))
    outbreak = ModelSpec(
        HouseholdProcess(fill(M + 1, n_rings), Exponential(M * 2.94 / REFF));
        attributes = [
            (rng, ind) -> (ind.state[:latent] = whole_days(rng, LATENT)),
            clinical_presentation(incubation_period = (rng, ind) -> ind.state[:latent]),
        ],
        progression = [
            Transition(:infectious; from = :infection, delay = (rng, ind) -> ind.state[:latent]),
            Transition(
                :recovered; from = :infectious,
                delay = (rng, ind) -> whole_days(rng, INFECTIOUS), terminal = true
            ),
        ],
        interventions = [
            Isolation(; delay = (rng, ind) -> rand(rng, Geometric(0.2)) + 1 - 1.0e-6, duration = Inf),
            ContactTracing(;
                probability = 1.0, delay = 0.0, eligibility = OnIsolation(),
                action = Enrol(), depth = 1
            ),
        ]
    )
    return add_design(
        outbreak, DESIGN,
        when -> RingVaccination(; efficacy = VE, dose_delay = when, delay_to_immunity = 4.0)
    )
end

function simulate_trial(rng, n_rings)
    state = simulate(ring_model(n_rings); rng)
    table = person_table(state, DESIGN; event = :onset, columns = (:isolated,))
    # Only detected cases count.
    table.event_time[.!coalesce.(table.isolated, false)] .= NaN
    return trial_data(table, DESIGN; count_from = 16.0, count_until = 37.0, exclude = :index)
end

# Risks and intracluster correlation from a large trial, then the sample size,
# as in the paper (15,000 rings).
large = simulate_trial(StableRNG(1), 15_000)
risk(arm) = mean(large.event[large.arm .== arm])
risk_intervention, risk_control = risk("intervention"), risk("control")
icc = intracluster_correlation(large)
n_rings = cluster_sample_size(risk_control, risk_intervention; cluster_size = M, icc)
println("Rings enrolled: $(length(unique(large.cluster))) of 15000")
println("Risk in the window: immediate $(round(risk_intervention, digits = 4)), delayed $(round(risk_control, digits = 4))")
println("Intracluster correlation: $(round(icc, digits = 4))")
println("Rings per arm for 80% power: $n_rings (paper: 89)")

# Trials of that size: the estimate as in the paper, one minus the ratio of
# cumulative incidence, and power from the cluster-level analysis. Rings are
# simulated until enough are enrolled.
rng = StableRNG(2)
enrolled_share = length(unique(large.cluster)) / 15_000
estimates = [
    begin
        data = simulate_trial(rng, ceil(Int, 2 * n_rings / enrolled_share))
        (
            pooled = estimate_effect(AttackRateRatio(), arm_counts(data; outcome = :event)),
            cluster = estimate_effect(ClusterRiskRatio(), data),
        )
    end for _ in 1:200
]
pooled = [e.pooled for e in estimates]
clustered = [e.cluster for e in estimates]
q(x) = round.(quantile(x, [0.25, 0.5, 0.75]), digits = 3)
println("Estimate over 200 trials, quartiles: $(q([e.effect for e in pooled])) (paper: average 0.698)")
println("95% interval ignoring clustering, median bounds: ($(round(median(e.lower for e in pooled), digits = 3)), $(round(median(e.upper for e in pooled), digits = 3)))")
println("95% interval, cluster-level analysis, median bounds: ($(round(median(e.lower for e in clustered), digits = 3)), $(round(median(e.upper for e in clustered), digits = 3))) (paper: average (0.285, 0.872))")
println("Power, pooled analysis: $(mean(e.lower > 0 for e in pooled))")
println("Power, cluster-level analysis: $(mean(e.lower > 0 for e in clustered))")
