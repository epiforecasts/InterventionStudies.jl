# Reproduction of the baseline ring vaccination trial of Hitchings, Grais and
# Lipsitch (2017), PLoS Negl Trop Dis 11(3): e0005470, with EpiBranch.jl.
# Run with `julia --project=../test hitchings2017.jl` from this folder.
#
# Model, from the paper's Table 1 and S1 Appendix: each ring is 50 people
# around one index case (not counted), mixing homogeneously with no infection
# from outside. Latent and infectious periods are gamma (means 9.31 and 7.41
# days, variances 27.92 and 10.49). Infectious people are detected with
# probability 0.2 a day, and detection ends their infectiousness. A ring is
# enrolled when its index case is detected; rings whose index is never
# detected are not enrolled. Rings are randomised to vaccination on day 1 or
# day 22 after enrolment, with a leaky vaccine whose efficacy rises linearly to
# 0.7 over 6 days. Cases count if detected with symptom onset between days 16
# and 37 after enrolment. The transmission rate per pair is Reff / m / 2.94.
#
# The paper's model steps in days: each day infectious people infect, then are
# detected with probability 0.2. Here transmission is in continuous time, but
# latent and infectious periods are whole days and detection falls on day k of
# infectiousness with probability 0.8^(k - 1) 0.2, so a detected person has
# been infectious for at least one day, as in the paper. The vaccine's linear
# ramp is replaced by full protection from its midpoint, 4 days after
# vaccination. Symptom onset is taken to be the start of infectiousness.
#
# Rings whose index case is never detected are not enrolled, as the S1
# Appendix says. The published code instead keeps simulating such a ring until
# any of its cases is detected and enrols it then, so its rings start with more
# people already infected (0.87 exposed or infectious at enrolment, against
# 0.64 here) and have higher risks in the counting window (1.33% delayed and
# 0.45% immediate in a run of the published code with 3,000 rings). The paper reports, for the baseline: 89 rings per arm for 80%
# power, and an average estimate of 69.81% with average 95% CI (28.5, 87.2).

using EpiBranch, InterventionStudies, DataFrames, Distributions, StableRNGs, Statistics

const M = 50
const REFF = 0.61
const VE = 0.7
const LATENT = Gamma(9.31^2 / 27.92, 27.92 / 9.31)
const INFECTIOUS = Gamma(7.41^2 / 10.49, 10.49 / 7.41)
const DETECTION = Geometric(0.2)  # failures before detection, so the day is this plus one
whole_days(rng, d) = ceil(Int, rand(rng, d))
const DESIGN = RingTrial(intervention_delay = 1.0, control_intervention_delay = 22.0)

# HouseholdProcess numbers people household by household, and draws attributes
# in that order before it assigns households, so each ring's values are kept by
# person number, starting afresh with the first person of each simulation.
function ring_attributes()
    rings = Dict{Int, Tuple{Float64, Symbol}}()
    return (rng, ind) -> begin
        ring, position = divrem(ind.id - 1, M + 1)
        index = position == 0
        index && ring == 0 && empty!(rings)
        latent, infectious = whole_days(rng, LATENT), whole_days(rng, INFECTIOUS)
        detection = rand(rng, DETECTION) + 1
        # Only rings whose index case is detected are enrolled.
        while index && detection > infectious
            detection = rand(rng, DETECTION) + 1
        end
        if index
            rings[ring] = (latent + detection, rand(rng) < DESIGN.allocation ? :intervention : :control)
        end
        enrolment, arm = rings[ring]
        ind.state[:ring] = ring
        ind.state[:ring_index] = index
        ind.state[:arm] = arm
        ind.state[:enrolment_time] = enrolment
        ind.state[:latent] = float(latent)
        ind.state[:removal_delay] = float(min(infectious, detection))
        ind.state[:detected] = detection <= infectious
    end
end

function ring_model(n_rings)
    beta = REFF / M / 2.94
    vaccinate = MassVaccination(
        efficacy = VE, mode = LeakyMode(), delay_to_immunity = 4.0,
        eligibility_time = (rng, ind) -> ind.state[:ring_index] ? Inf :
            ind.state[:enrolment_time] + (
                ind.state[:arm] == :intervention ? DESIGN.intervention_delay :
                DESIGN.control_intervention_delay
            )
    )
    return ModelSpec(
        HouseholdProcess(fill(M + 1, n_rings), Exponential(1 / beta));
        progression = [
            Transition(:infectious; from = :infection, delay = (rng, ind) -> ind.state[:latent]),
            Transition(
                :recovered; from = :infectious,
                delay = (rng, ind) -> ind.state[:removal_delay], terminal = true
            ),
        ],
        attributes = ring_attributes(), interventions = [vaccinate]
    )
end

function simulate_trial(rng, n_rings)
    state = simulate(ring_model(n_rings); initial_cases = 1:(M + 1):(n_rings * (M + 1)), rng)
    people = individuals(state)
    onset(ind) = is_infected(ind) && ind.state[:detected] ?
        get(ind.state, :infectious_time, NaN) : NaN
    table = DataFrame(
        arm = [String(ind.state[:arm]) for ind in people],
        cluster = [ind.state[:ring] for ind in people],
        enrolment_time = [ind.state[:enrolment_time] for ind in people],
        event_time = [onset(ind) for ind in people],
        index = [ind.state[:ring_index] for ind in people],
    )
    return trial_data(table, DESIGN; count_from = 16.0, count_until = 37.0, exclude = :index)
end

# Risks and intracluster correlation from a large trial, then the sample size,
# as in the paper (15,000 rings).
large = simulate_trial(StableRNG(1), 15_000)
risk(arm) = mean(large.event[large.arm .== arm])
risk_vaccine, risk_control = risk("intervention"), risk("control")
icc = intracluster_correlation(large)
n_rings = cluster_sample_size(risk_control, risk_vaccine; cluster_size = M, icc)
println("Risk in the window: immediate $(round(risk_vaccine, digits = 4)), delayed $(round(risk_control, digits = 4))")
println("Intracluster correlation: $(round(icc, digits = 4))")
println("Rings per arm for 80% power: $n_rings (paper: 89)")

# Trials at that size: estimate as in the paper, one minus the ratio of
# cumulative incidence, and power from the cluster-level analysis.
rng = StableRNG(2)
estimates = [
    begin
        data = simulate_trial(rng, 2 * n_rings)
        (
            pooled = estimate_effect(AttackRateRatio(), arm_counts(data; outcome = :event)),
            cluster = estimate_effect(ClusterRiskRatio(), data),
        )
    end for _ in 1:200
]
pooled = [e.pooled for e in estimates]
println("Median estimate over 200 trials: $(round(median(e.effect for e in pooled), digits = 3)) (paper: 0.698)")
clustered = [e.cluster for e in estimates]
println("Median 95% interval ignoring clustering: ($(round(median(e.lower for e in pooled), digits = 3)), $(round(median(e.upper for e in pooled), digits = 3)))")
println("Median 95% interval, cluster-level analysis: ($(round(median(e.lower for e in clustered), digits = 3)), $(round(median(e.upper for e in clustered), digits = 3))) (paper: average (0.285, 0.872))")
println("Power, pooled analysis: $(mean(e.lower > 0 for e in pooled))")
println("Power, cluster-level analysis: $(mean(e.cluster.lower > 0 for e in estimates))")
