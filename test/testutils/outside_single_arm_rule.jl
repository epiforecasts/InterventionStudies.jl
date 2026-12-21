struct FirstSuccesses <: AbstractSingleArmRule
    needed::Int
    maximum::Int
end

InterventionStudies.maximum_size(rule::FirstSuccesses) = rule.maximum

function InterventionStudies.conclusion(rule::FirstSuccesses, successes, n)
    successes >= rule.needed && return :success
    return n >= rule.maximum ? :failure : :continue
end
