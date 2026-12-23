"""
    AbstractSpending

Supertype of alpha-spending functions for group-sequential monitoring. A new
spending function subtypes it and adds a method of
`InterventionStudies.alpha_spent(spending, t, alpha)`, the type I error spent
by information fraction `t` for a one-sided type I error `alpha`.
"""
abstract type AbstractSpending end

"""
    OBrienFlemingSpending()

The spending function of Lan and DeMets that approximates O'Brien-Fleming
boundaries, `2 - 2Φ(z / √t)` for a one-sided type I error `a`, with `z` the
`1 - a / 2` quantile of the standard normal. It spends almost nothing at early
looks, so stopping early needs a very large effect.
"""
struct OBrienFlemingSpending <: AbstractSpending end

"""
    PocockSpending()

The spending function of Lan and DeMets that approximates Pocock boundaries,
`a log(1 + (e - 1) t)` for a one-sided type I error `a`, which spends the type I error more evenly over the
looks.
"""
struct PocockSpending <: AbstractSpending end

"""
    InterventionStudies.alpha_spent(spending, t, alpha)

The one-sided type I error that `spending`, an [`AbstractSpending`](@ref), has spent by information fraction `t` in `[0, 1]`, for a total one-sided type I error `alpha`. It rises from 0 at `t = 0` to `alpha` at `t = 1`.
"""
function alpha_spent end

function alpha_spent(::OBrienFlemingSpending, t, alpha)
    return 2 - 2 * cdf(Normal(), quantile(Normal(), 1 - alpha / 2) / sqrt(t))
end
alpha_spent(::PocockSpending, t, alpha) = alpha * log(1 + (exp(1) - 1) * t)

"""
    sequential_boundaries(information; alpha = 0.05,
                          spending = OBrienFlemingSpending(), grid = 2001)

Two-sided critical values of the z-statistic at each look of a group-sequential
trial, from an alpha-spending function. `information` holds the information
fraction at each look, increasing to 1 at the final analysis; for a trial
analysed by events it is the share of the planned events seen at each look.
The trial stops for efficacy or harm at the first look at which the absolute
z-statistic reaches the boundary, and the boundaries keep the overall type I
error at `alpha`. As in the R packages gsDesign and ldbounds, each side spends
half of `alpha` through the spending function. `grid` is the number of nodes
of the numerical integration and must be odd.

The boundaries are computed by numerical integration over the joint
distribution of the z-statistics at the looks (Armitage, McPherson and Rowe).
"""
function sequential_boundaries(
        information::AbstractVector{<:Real}; alpha::Real = 0.05,
        spending::AbstractSpending = OBrienFlemingSpending(), grid::Integer = 2001
    )
    t = _check_information(information)
    return _spending_boundaries(t, alpha, spending, grid)
end

# Boundaries at the looks so far. Later looks do not change them.
function _spending_boundaries(t, alpha, spending, grid)
    0 < alpha < 1 || throw(ArgumentError("alpha must be between 0 and 1"))
    spent = 0.0
    bounds, _ = _sequential(t, grid) do k, crossing
        target = 2 * alpha_spent(spending, t[k], alpha / 2) - spent
        # Crossing probability falls as the boundary rises, so bisect on it.
        lower, upper = 0.0, 40.0 * sqrt(t[k])
        for _ in 1:60
            mid = (lower + upper) / 2
            crossing(mid) > target ? (lower = mid) : (upper = mid)
        end
        c = (lower + upper) / 2
        spent += crossing(c)
        return c
    end
    return bounds
end

"""
    crossing_probability(boundaries, information; grid = 2001)

The probability that a trial with no effect stops at some look, when it stops
at the first look at which the absolute z-statistic reaches that look's
boundary: the overall type I error of a set of two-sided `boundaries` at the
information fractions `information`. With a boundary of 1.96 at every look,
this is the type I error of testing at the 5% level at each look. `grid` is
the number of nodes of the numerical integration and must be odd.
"""
function crossing_probability(
        boundaries::AbstractVector{<:Real}, information::AbstractVector{<:Real};
        grid::Integer = 2001
    )
    length(boundaries) == length(information) ||
        throw(ArgumentError("boundaries and information must have the same length"))
    all(>(0), boundaries) || throw(ArgumentError("boundaries must be positive"))
    t = _check_information(information)
    _, crossed = _sequential((k, crossing) -> boundaries[k] * sqrt(t[k]), t, grid)
    return sum(crossed)
end

function _check_information(information)
    t = collect(Float64, information)
    (all(>(0), t) && issorted(t) && allunique(t) && last(t) == 1) || throw(
        ArgumentError("information must increase strictly to 1")
    )
    return t
end

# Walks through the looks, holding the density of the score statistic (a
# Brownian motion at information t) on the region where the trial has not
# stopped. At each look `boundary(k, crossing)` gives the boundary on the score
# scale, where `crossing(c)` is the probability of first crossing ±c at look k.
# Returns the boundaries on the z scale and the crossing probability at each
# look.
function _sequential(boundary, t, grid)
    isodd(grid) || throw(ArgumentError("grid must be odd"))
    bounds = zeros(length(t))
    crossed = zeros(length(t))
    nodes, density = Float64[], Float64[]
    for k in eachindex(t)
        sd = sqrt(t[k] - (k == 1 ? 0.0 : t[k - 1]))
        crossing = k == 1 ? (c -> 2 * ccdf(Normal(), c / sd)) :
            _crossing(nodes, _simpson_weights(length(nodes)) .* density, sd)
        c = boundary(k, crossing)
        bounds[k] = c / sqrt(t[k])
        crossed[k] = crossing(c)
        new_nodes = collect(range(-c, c; length = _grid_size(grid, 2c, t, k)))
        density = k == 1 ? pdf.(Normal(0, sd), new_nodes) :
            _propagate(nodes, _simpson_weights(length(nodes)) .* density, new_nodes, sd)
        nodes = new_nodes
    end
    return bounds, crossed
end

# The probability of crossing ±c at the next look, from the density at the
# previous look times the Simpson weights.
function _crossing(nodes, weighted, sd)
    h = (nodes[end] - nodes[1]) / (length(nodes) - 1)
    return function (c)
        total = 0.0
        for i in eachindex(nodes)
            total += weighted[i] *
                (cdf(Normal(), (-c - nodes[i]) / sd) + ccdf(Normal(), (c - nodes[i]) / sd))
        end
        return h / 3 * total
    end
end

# The density at the next look on `new_nodes`, of the paths that have not stopped.
function _propagate(nodes, weighted, new_nodes, sd)
    h = (nodes[end] - nodes[1]) / (length(nodes) - 1)
    scale = h / 3 / (sd * sqrt(2pi))
    density = similar(new_nodes)
    for j in eachindex(new_nodes)
        total = 0.0
        for i in eachindex(nodes)
            total += weighted[i] * exp(-((new_nodes[j] - nodes[i]) / sd)^2 / 2)
        end
        density[j] = scale * total
    end
    return density
end

_simpson_weights(n) = [i == 1 || i == n ? 1 : iseven(i) ? 4 : 2 for i in 1:n]

"""
    z_statistic(estimate; level = 0.95)

The z-statistic of an estimate from [`estimate_effect`](@ref), recovered from
its interval on the log scale: `log(1 - effect)` divided by its standard
error, negative when the intervention protects. `level` is the level the
interval was computed at.
"""
function z_statistic(estimate; level::Real = 0.95)
    z = quantile(Normal(), (1 + level) / 2)
    se = (log(1 - estimate.lower) - log(1 - estimate.upper)) / (2z)
    return log(1 - estimate.effect) / se
end
