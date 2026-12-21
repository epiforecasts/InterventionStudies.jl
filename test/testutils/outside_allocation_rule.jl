# An allocation rule written outside InterventionStudies, through its public
# interface only: allocate to the intervention arm with probability `high`
# while it has fewer cases than the control arm, and with one half otherwise.
struct ChaseTheLeader <: AbstractAllocationRule
    high::Float64
end

InterventionStudies.allocation_probability(rule::ChaseTheLeader, rng, summary) =
    summary.cases.intervention < summary.cases.control ? rule.high : 0.5
