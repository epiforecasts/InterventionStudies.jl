"""
    AbstractSingleArmRule

Supertype of the stopping rules of a single-arm trial with a binary outcome,
monitored after each outcome: the rule looks at the number of successes among
the `n` outcomes so far. A new rule subtypes it and adds two methods:

- `InterventionStudies.conclusion(rule, successes, n)` returns the conclusion
  the trial stops with, a `Symbol`, or `:continue`.
- `InterventionStudies.maximum_size(rule)` returns the number of outcomes by
  which the trial has always stopped. At that size `conclusion` must not
  return `:continue`.

[`monitor`](@ref) applies a rule to the outcomes of a trial, and
[`stopping_distribution`](@ref) gives the exact probability of each conclusion
at each size.
"""
abstract type AbstractSingleArmRule end

"""
    InterventionStudies.conclusion(rule::AbstractSingleArmRule, successes::Integer, n::Integer)

The conclusion of a single-arm trial with `rule` after `n` outcomes of which
`successes` are successes: the `Symbol` the trial stops with, or `:continue`. A
new rule adds a method. There is a second method for
[`AbstractScoreBoundary`](@ref).
"""
conclusion(rule::AbstractSingleArmRule, successes::Integer, n::Integer)

"""
    InterventionStudies.maximum_size(rule::AbstractSingleArmRule)

The number of outcomes by which a trial with `rule` has always stopped. A new
rule adds a method. At that size [`conclusion`](@ref InterventionStudies.conclusion)
does not return `:continue`.
"""
function maximum_size end

"""
    StoppingLine(intercept, slope; from = 1)

A straight stopping boundary of a single-arm trial: the number of successes
`intercept + slope * n` after `n` outcomes. The line is in force once `n`
reaches `from`.
"""
struct StoppingLine
    intercept::Float64
    slope::Float64
    from::Int
    function StoppingLine(intercept::Real, slope::Real; from::Integer = 1)
        from >= 1 || throw(ArgumentError("from must be at least 1"))
        return new(intercept, slope, from)
    end
end

_at(line::StoppingLine, n) = line.intercept + line.slope * n

"""
    SingleArmFutility(line, maximum)

A single-arm trial that stops early for futility: it stops with the
conclusion `:lower` when the successes among `n` outcomes are at or below the
[`StoppingLine`](@ref) `line`, and with `:completed` when it reaches `maximum`
outcomes without having done so. This is the form of the futility design of
Whitehead and Matsushita.
"""
struct SingleArmFutility <: AbstractSingleArmRule
    line::StoppingLine
    maximum::Int
    function SingleArmFutility(line::StoppingLine, maximum::Integer)
        maximum >= 1 || throw(ArgumentError("maximum must be at least 1"))
        return new(line, maximum)
    end
end

maximum_size(rule::SingleArmFutility) = rule.maximum

function conclusion(rule::SingleArmFutility, successes::Integer, n::Integer)
    n >= rule.line.from && successes <= _at(rule.line, n) && return :lower
    return n >= rule.maximum ? :completed : :continue
end

"""
    ThreeConclusionRule(; upper, middle_upper, middle_lower, lower, maximum)

A single-arm trial with three conclusions, bounded by four
[`StoppingLine`](@ref)s. After `n` outcomes with `s` successes the trial stops
with

- `:upper` when `s` is at or above `upper`,
- `:lower` when `s` is at or below `lower`,
- `:middle` when `s` is at or below `middle_upper` and at or above
  `middle_lower`, once both lines are in force.

Between `upper` and `middle_upper`, and between `middle_lower` and `lower`,
the trial continues. A trial that reaches `maximum` outcomes without meeting
a line stops with `:middle`. This is the form of the phase II design of Cooper
et al. (2015), related to the double triangular test.
"""
struct ThreeConclusionRule <: AbstractSingleArmRule
    upper::StoppingLine
    middle_upper::StoppingLine
    middle_lower::StoppingLine
    lower::StoppingLine
    maximum::Int
    function ThreeConclusionRule(;
            upper::StoppingLine, middle_upper::StoppingLine, middle_lower::StoppingLine,
            lower::StoppingLine, maximum::Integer
        )
        maximum >= 1 || throw(ArgumentError("maximum must be at least 1"))
        return new(upper, middle_upper, middle_lower, lower, maximum)
    end
end

maximum_size(rule::ThreeConclusionRule) = rule.maximum

function conclusion(rule::ThreeConclusionRule, successes::Integer, n::Integer)
    n >= rule.upper.from && successes >= _at(rule.upper, n) && return :upper
    n >= rule.lower.from && successes <= _at(rule.lower, n) && return :lower
    n >= max(rule.middle_upper.from, rule.middle_lower.from) &&
        _at(rule.middle_lower, n) <= successes <= _at(rule.middle_upper, n) && return :middle
    return n >= rule.maximum ? :middle : :continue
end

"""
    monitor(rule::AbstractSingleArmRule, outcomes)

Apply the stopping rule of a single-arm trial to `outcomes`, which holds
`true` for a success and `false` for a failure in the order in which the
outcomes arrive. Returns a named tuple `(n, conclusion)`: the number of
outcomes at which the trial stops, and the conclusion. If the outcomes run out
before the trial stops, `n` is their number and the conclusion is `:continue`.
"""
function monitor(rule::AbstractSingleArmRule, outcomes)
    successes = n = 0
    for outcome in outcomes
        n += 1
        successes += outcome
        reached = conclusion(rule, successes, n)
        reached === :continue || return (n = n, conclusion = reached)
    end
    return (n = n, conclusion = :continue)
end

"""
    stopping_distribution(rule::AbstractSingleArmRule, p)

The exact probability that a single-arm trial under `rule` stops at each size
with each conclusion, when each outcome is a success with probability `p`.

Returns a `DataFrame` with the columns `n`, `conclusion` and `probability`,
one row for each size and conclusion the trial can stop with. The
probabilities add to one, and the expected size of the trial is
`sum(n .* probability)`.
"""
function stopping_distribution(rule::AbstractSingleArmRule, p::Real)
    0 <= p <= 1 || throw(ArgumentError("p must be between 0 and 1"))
    maximum = maximum_size(rule)
    # ongoing[s + 1] is the probability of having s successes without having stopped.
    ongoing = zeros(maximum + 1)
    ongoing[1] = 1.0
    out = DataFrame(n = Int[], conclusion = Symbol[], probability = Float64[])
    for n in 1:maximum
        stopped = Dict{Symbol, Float64}()
        for s in n:-1:0
            mass = ongoing[s + 1] * (1 - p) + (s > 0 ? ongoing[s] * p : 0.0)
            reached = conclusion(rule, s, n)
            if reached === :continue
                n < maximum || throw(
                    ArgumentError("the rule does not stop at its maximum size with $s successes")
                )
                ongoing[s + 1] = mass
            else
                ongoing[s + 1] = 0.0
                mass > 0 && (stopped[reached] = get(stopped, reached, 0.0) + mass)
            end
        end
        for reached in sort!(collect(keys(stopped)))
            push!(out, (n, reached, stopped[reached]))
        end
    end
    return out
end
