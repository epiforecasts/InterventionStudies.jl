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

function alpha_spent(::OBrienFlemingSpending, t, alpha)
    return 2 - 2 * cdf(Normal(), quantile(Normal(), 1 - alpha / 2) / sqrt(t))
end
alpha_spent(::PocockSpending, t, alpha) = alpha * log(1 + (exp(1) - 1) * t)

"""
    sequential_boundaries(information; alpha = 0.05,
                          spending = OBrienFlemingSpending())

Two-sided critical values of the z-statistic at each look of a group-sequential
trial, from an alpha-spending function. `information` holds the information
fraction at each look, increasing to 1 at the final analysis; for a trial
analysed by events it is the share of the planned events seen at each look.
The trial stops for efficacy or harm at the first look at which the absolute
z-statistic reaches the boundary, and the boundaries keep the overall type I
error at `alpha`. As in the R packages gsDesign and ldbounds, each side spends
half of `alpha` through the spending function.

The boundaries are computed by numerical integration over the joint
distribution of the z-statistics at the looks (Armitage, McPherson and Rowe).
"""
function sequential_boundaries(
        information::AbstractVector{<:Real}; alpha::Real = 0.05,
        spending::AbstractSpending = OBrienFlemingSpending(), grid::Integer = 2001
    )
    0 < alpha < 1 || throw(ArgumentError("alpha must be between 0 and 1"))
    t = collect(Float64, information)
    (all(>(0), t) && issorted(t) && allunique(t) && last(t) == 1) || throw(
        ArgumentError("information must increase strictly to 1")
    )
    bounds = zeros(length(t))
    spent = 0.0
    # Density of the score statistic (Brownian motion at information t) on the
    # region where the trial has not stopped, held on a grid.
    nodes, density = Float64[], Float64[]
    for k in eachindex(t)
        target = 2 * alpha_spent(spending, t[k], alpha / 2) - spent
        previous = k == 1 ? 0.0 : t[k - 1]
        sd = sqrt(t[k] - previous)
        crossing = if k == 1
            c -> 2 * ccdf(Normal(), c / sd)
        else
            c -> _integrate(
                nodes, density .* (cdf.(Normal(), (-c .- nodes) ./ sd) .+ ccdf.(Normal(), (c .- nodes) ./ sd))
            )
        end
        # Crossing probability falls as the boundary rises, so bisect on it.
        lower, upper = 0.0, 40.0 * sqrt(t[k])
        for _ in 1:200
            mid = (lower + upper) / 2
            crossing(mid) > target ? (lower = mid) : (upper = mid)
        end
        c = (lower + upper) / 2
        bounds[k] = c / sqrt(t[k])
        spent += crossing(c)
        new_nodes = collect(range(-c, c; length = grid))
        density = if k == 1
            pdf.(Normal(0, sd), new_nodes)
        else
            [_integrate(nodes, density .* pdf.(Normal(s, sd), nodes)) for s in new_nodes]
        end
        nodes = new_nodes
    end
    return bounds
end

# Simpson's rule on an evenly spaced grid with an odd number of nodes.
function _integrate(x, y)
    h = (x[end] - x[1]) / (length(x) - 1)
    w = [i == 1 || i == length(x) ? 1 : iseven(i) ? 4 : 2 for i in eachindex(x)]
    return h / 3 * sum(w .* y)
end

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
