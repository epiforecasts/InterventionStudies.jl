struct ChaseTheLeader <: AbstractAllocationRule
    high::Float64
end

InterventionStudies.allocation_probability(rule::ChaseTheLeader, rng, summary) =
    summary.cases.intervention < summary.cases.control ? rule.high : 0.5
