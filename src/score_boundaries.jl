"""
    score_statistics(counts::ArmCounts)

The efficient score `z` and the Fisher information `v` for the log odds ratio
of a binary outcome between two arms, at no difference between them
(Whitehead). With `n` participants, of whom `c` are cases,
`z = (n_intervention * cases_control - n_control * cases_intervention) / n`
and `v = n_intervention * n_control * c * (n - c) / n^3`. The log odds ratio is
that of a case, control over intervention, and `z` is positive when the
intervention arm has the smaller share of cases. With arms of equal size
`z` is half the difference in the number of cases, and `v` grows in proportion
to `n`. `z^2 / v` is the chi-squared statistic of Pearson without continuity
correction.

Returns a named tuple `(z, v)`. A sequential test on the score scale, such as
a [`TriangularTest`](@ref), compares `z` with boundaries that depend on `v`.
"""
function score_statistics(counts::ArmCounts)
    # In floating point: the integer products pass the range of `Int64` in a
    # large trial.
    n_i, n_c = float(counts.n_intervention), float(counts.n_control)
    n = n_i + n_c
    n > 0 || throw(ArgumentError("there are no participants"))
    cases = counts.cases_intervention + counts.cases_control
    z = (n_i * counts.cases_control - n_c * counts.cases_intervention) / n
    v = (n_i / n) * (n_c / n) * cases * ((n - cases) / n)
    return (z = z, v = v)
end

"""
    AbstractScoreBoundary

Supertype of the stopping boundaries of a sequential test on the score scale:
the test looks at the score statistic `z` when its information is `v`, as
[`score_statistics`](@ref) gives them, and stops when `z` leaves an interval
that depends on `v`. A new boundary subtypes it and adds a method of
`InterventionStudies.score_bounds(boundary, v)`, which returns the ends
`(lower, upper)` of that interval. The test stops with the conclusion `:lower`
when `z <= lower` and with `:upper` when `z >= upper`. Where both hold, at a
look at which the boundaries have met, it stops with `:lower`. An end of
`-Inf` or `Inf` is a side without a boundary.

[`monitor`](@ref) applies a boundary to the statistics of a trial, and
[`stopping_distribution`](@ref) gives the probability of each conclusion at
each look.
"""
abstract type AbstractScoreBoundary end

"""
    InterventionStudies.score_bounds(boundary::AbstractScoreBoundary, v)

The interval `(lower, upper)` of the score statistic at information `v` inside
which a test with `boundary` continues. An end of `-Inf` or `Inf` is a side
without a boundary.
"""
function score_bounds end

"""
    InterventionStudies.conclusion(boundary::AbstractScoreBoundary, z::Real, v::Real)

The conclusion of a test with `boundary` at a look with score statistic `z` and
information `v`: `:lower` when `z <= lower`, `:upper` when `z >= upper`, with
`(lower, upper)` from [`score_bounds`](@ref InterventionStudies.score_bounds),
and otherwise `:continue`. It is `:continue` while `v` is not positive. There
is a second method for [`AbstractSingleArmRule`](@ref).
"""
conclusion(boundary::AbstractScoreBoundary, z::Real, v::Real)

"""
    TriangularTest(intercept, slope)

The triangular test of Whitehead: a sequential test that stops with `:upper`,
for a benefit of the intervention, when `z >= intercept + slope * v`, and with
`:lower`, for no evidence of one, when `z <= -intercept + 3 * slope * v`. The
two lines meet at `v = intercept / slope`, which bounds the size of the trial.
The lower line rises faster than the upper one, and a trial of an intervention
that does not work stops early.
"""
struct TriangularTest{T <: Real} <: AbstractScoreBoundary
    intercept::T
    slope::T
    function TriangularTest(intercept::Real, slope::Real)
        (intercept > 0 && slope > 0) ||
            throw(ArgumentError("intercept and slope must be positive"))
        return new{promote_type(typeof(intercept), typeof(slope))}(intercept, slope)
    end
end

function score_bounds(test::TriangularTest, v)
    return (-test.intercept + 3 * test.slope * v, test.intercept + test.slope * v)
end

"""
    OneSidedRepeatedTest(alpha)

A one-sided test at the level `alpha` repeated at each look: the test stops
with `:upper` at the first look at which the z-statistic `z / sqrt(v)` reaches
the `1 - alpha` quantile of the standard normal. Its overall type I error
grows with the number of looks, as [`stopping_distribution`](@ref) shows.
"""
struct OneSidedRepeatedTest{T <: Real} <: AbstractScoreBoundary
    alpha::T
    function OneSidedRepeatedTest(alpha::Real)
        0 < alpha < 1 || throw(ArgumentError("alpha must be between 0 and 1"))
        return new{typeof(alpha)}(alpha)
    end
end

function score_bounds(test::OneSidedRepeatedTest, v)
    return (-Inf, quantile(Normal(), 1 - test.alpha) * sqrt(v))
end

function conclusion(boundary::AbstractScoreBoundary, z::Real, v::Real)
    # A boundary that passes through zero would stop a trial that has no
    # information yet, where the score statistic is zero by construction.
    v > 0 || return :continue
    lower, upper = score_bounds(boundary, v)
    return z <= lower ? :lower : z >= upper ? :upper : :continue
end

"""
    monitor(boundary::AbstractScoreBoundary, z, v)

Apply a sequential test on the score scale to a trial with the score
statistics `z` and their information `v` at each look, as
[`score_statistics`](@ref) gives them. Returns a named tuple `(look,
conclusion)`: the first look at which the test stops, and `:lower` or
`:upper`. A trial that reaches the last look without stopping returns that
look and `:continue`.
"""
function monitor(
        boundary::AbstractScoreBoundary, z::AbstractVector{<:Real}, v::AbstractVector{<:Real}
    )
    (length(z) == length(v) && !isempty(z)) ||
        throw(ArgumentError("z and v must have the same length, with at least one look"))
    for look in eachindex(z, v)
        reached = conclusion(boundary, z[look], v[look])
        reached === :continue || return (look = look, conclusion = reached)
    end
    return (look = length(z), conclusion = :continue)
end

# The most nodes a look may take. Two looks closer than this resolves are refused.
const _MAX_GRID = 20_001

# The number of nodes at `look`, an odd number of at least `grid`. Simpson's
# rule needs a spacing well below the standard deviation of the increment the
# density was formed with and of the increment it is next integrated against.
function _grid_size(grid, width, v, look)
    step = v[look] - (look == 1 ? 0.0 : v[look - 1])
    look < length(v) && (step = min(step, v[look + 1] - v[look]))
    intervals = ceil(Int, min(3 * width / sqrt(step), 2.0 * _MAX_GRID))
    needed = intervals + isodd(intervals) + 1
    needed <= _MAX_GRID || throw(
        ArgumentError(
            "the looks around an information of $(v[look]) are too close for the " *
                "numerical integration; merge them into one look"
        )
    )
    return max(grid, needed)
end

"""
    stopping_distribution(boundary::AbstractScoreBoundary, information;
                          log_odds_ratio = 0, grid = 2001)

The probability that a sequential test on the score scale stops at each look
with each conclusion, for looks at the Fisher information `information`
(increasing) and a true effect `log_odds_ratio` on the scale of the score. For
the score of `score_statistics` that is the log odds ratio of a case, control
over intervention, which is positive when the intervention protects (an
efficacy of `e` is `log_odds_ratio = -log(1 - e)` for a rare outcome). The
score statistic is taken as normal with independent increments, of mean
`log_odds_ratio * v` and variance `v` at information `v`. This holds closely for
large samples and effects that are not large.

Returns a `DataFrame` with the columns `look`, `information`, `conclusion`
(`:lower` or `:upper`) and `probability`, and a last row with the conclusion
`:continue` for trials that pass the last look without stopping. The
probabilities add to one. The power of a test is the sum over the rows with
the conclusion `:upper`. Two looks with almost no information between them need a finer
integration, and looks too close for it throw an `ArgumentError`.

The probabilities are computed by numerical integration over the distribution
of the score statistic at each look (Armitage, McPherson and Rowe). `grid` is
the number of nodes of the integration and must be odd.
"""
function stopping_distribution(
        boundary::AbstractScoreBoundary, information::AbstractVector{<:Real};
        log_odds_ratio::Real = 0, grid::Integer = 2001
    )
    v = collect(Float64, information)
    (!isempty(v) && all(>(0), v) && issorted(v) && allunique(v)) ||
        throw(ArgumentError("information must be positive and increase strictly"))
    isodd(grid) || throw(ArgumentError("grid must be odd"))
    out = DataFrame(
        look = Int[], information = Float64[], conclusion = Symbol[], probability = Float64[]
    )
    # The density of the score statistic among trials that have not stopped,
    # at `nodes`. Before the first look all trials are at zero.
    nodes, weighted = [0.0], [1.0]
    for look in eachindex(v)
        step = v[look] - (look == 1 ? 0.0 : v[look - 1])
        increment = Normal(log_odds_ratio * step, sqrt(step))
        lower, upper = score_bounds(boundary, v[look])
        upper = max(upper, lower)
        at_lower = sum(w * cdf(increment, lower - x) for (x, w) in zip(nodes, weighted))
        at_upper = sum(w * ccdf(increment, upper - x) for (x, w) in zip(nodes, weighted))
        push!(out, (look, v[look], :lower, at_lower))
        push!(out, (look, v[look], :upper, at_upper))
        # Beyond ten standard deviations from its mean the score statistic has
        # no mass worth integrating, which keeps the grid finite on an open side.
        centre, spread = log_odds_ratio * v[look], 10 * sqrt(v[look])
        from, to = max(lower, centre - spread), min(upper, centre + spread)
        if from < to
            new_nodes = collect(range(from, to; length = _grid_size(grid, to - from, v, look)))
            density = [
                sum(w * pdf(increment, y - x) for (x, w) in zip(nodes, weighted))
                    for y in new_nodes
            ]
            nodes = new_nodes
            weighted = (to - from) / (length(nodes) - 1) / 3 .*
                _simpson_weights(length(nodes)) .* density
        else
            nodes, weighted = [0.0], [0.0]
        end
    end
    push!(out, (length(v), last(v), :continue, sum(weighted)))
    return out
end
