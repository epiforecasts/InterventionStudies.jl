# An outcome model written outside InterventionStudies, through its public
# interface only: a beta posterior for the probability of a case in an arm
# from the prior of Jeffreys.
struct JeffreysBinary <: AbstractOutcomeModel end

function InterventionStudies.arm_posterior(::JeffreysBinary, summary, arm)
    cases, n = summary.cases[arm], summary.participants[arm]
    return Beta(0.5 + cases, 0.5 + n - cases)
end
