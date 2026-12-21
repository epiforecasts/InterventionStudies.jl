# A rule for a single-arm trial written outside InterventionStudies, through
# its public interface only: stop for success at a number of successes, or
# for failure at the maximum size.
struct FirstSuccesses <: AbstractSingleArmRule
    needed::Int
    maximum::Int
end

InterventionStudies.maximum_size(rule::FirstSuccesses) = rule.maximum

function InterventionStudies.conclusion(rule::FirstSuccesses, successes, n)
    successes >= rule.needed && return :success
    return n >= rule.maximum ? :failure : :continue
end
