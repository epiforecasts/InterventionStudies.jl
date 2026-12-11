"""
    AbstractLogOddsRatioPrior

Supertype of the priors that [`ConditionalLogistic`](@ref) takes for the log
odds ratio of vaccination: [`NormalPrior`](@ref) and
[`UniformOddsRatioPrior`](@ref).
"""
abstract type AbstractLogOddsRatioPrior end

"""
    NormalPrior(sd)

A normal prior with mean zero and standard deviation `sd` on the log odds ratio.
"""
struct NormalPrior <: AbstractLogOddsRatioPrior
    sd::Float64
    function NormalPrior(sd::Real)
        sd > 0 && isfinite(sd) || throw(ArgumentError("sd must be positive and finite"))
        return new(sd)
    end
end

"""
    UniformOddsRatioPrior(lower, upper)

A prior that is uniform on the odds ratio between `lower` and `upper`.
"""
struct UniformOddsRatioPrior <: AbstractLogOddsRatioPrior
    lower::Float64
    upper::Float64
    function UniformOddsRatioPrior(lower::Real, upper::Real)
        0 < lower < upper < Inf || throw(ArgumentError("need 0 < lower < upper < Inf"))
        return new(lower, upper)
    end
end

# Beyond 20 on the log scale the odds ratio is no different in practice.
_prior_range(p::NormalPrior) = (-1, 1) .* min(8 * p.sd, 20.0)
_prior_range(p::UniformOddsRatioPrior) = (log(p.lower), log(p.upper))
_log_prior(p::NormalPrior, theta) = -theta^2 / (2 * p.sd^2)
_log_prior(::UniformOddsRatioPrior, theta) = theta

"""
    ConditionalLogistic(; strata, covariates = Symbol[], prior = nothing)

Efficacy as one minus the odds ratio of vaccination among test-positive over
test-negative people within strata, from the exact conditional likelihood, as
`survival::clogit(method = "exact")` fits it. The denominator of each stratum
is computed by the recursion of Gail, Lubin and Rubinstein (1981). Strata with
only test-positive or only test-negative people are dropped.

`strata` names a column that identifies the stratum. `covariates` names
columns of further variables, whose coefficients are fitted with the log odds
ratio. Without a `prior`, the estimate is the maximum likelihood estimate with
a Wald interval. With a `prior`, a [`NormalPrior`](@ref) or a
[`UniformOddsRatioPrior`](@ref), it is the posterior median with an equal-tailed
credible interval of the log odds ratio, computed on a grid with the
covariates profiled out. It stays finite when no vaccinated person tests
positive.
"""
struct ConditionalLogistic{P <: Union{Nothing, AbstractLogOddsRatioPrior}} <: AbstractEstimator
    strata::Symbol
    covariates::Vector{Symbol}
    prior::P
end

function ConditionalLogistic(;
        strata::Symbol, covariates = Symbol[],
        prior::Union{Nothing, AbstractLogOddsRatioPrior} = nothing
    )
    return ConditionalLogistic(strata, collect(Symbol, covariates), prior)
end

"""
    estimate_effect(estimator::ConditionalLogistic, data; level = 0.95)

Estimate efficacy from test-negative data with the columns `vaccinated` and
`test_positive`, the stratum column and any covariates. Returns a named tuple
`(effect, lower, upper)`. Without a prior all three are `NaN` when the
estimate is not finite, as when no vaccinated person tests positive, or when
no stratum holds both kinds of person.
"""
function estimate_effect(est::ConditionalLogistic, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    est.prior === nothing && return _effect_interval(log_ratio_se(est, data)..., level)
    lo, med, hi = _posterior_quantiles(est, data, ((1 - level) / 2, 0.5, (1 + level) / 2))
    return (effect = 1 - exp(med), lower = 1 - exp(hi), upper = 1 - exp(lo))
end

function log_ratio_se(est::ConditionalLogistic, data)
    est.prior === nothing ||
        throw(ArgumentError("a ConditionalLogistic with a prior does not give a log ratio and standard error"))
    strata = _clogit_strata(est, data)
    isempty(strata) && return (NaN, NaN)
    p = length(est.covariates) + 1
    beta = _clogit_newton(strata, zeros(p), trues(p))
    beta === nothing && return (NaN, NaN)
    _, _, hessian = _clogit_derivatives(strata, beta)
    variance = inv(Symmetric(-hessian))[1, 1]
    return (beta[1], variance > 0 ? sqrt(variance) : NaN)
end

# One entry per stratum with both kinds of person: the covariate matrix with
# vaccination in the first column, the number of test-positive people and the
# sum of the rows of those people.
function _clogit_strata(est::ConditionalLogistic, data)
    columns = Tables.columntable(data)
    n = length(columns.vaccinated)
    x = hcat(
        Float64.(collect(Bool, columns.vaccinated)),
        (Float64.(Tables.getcolumn(columns, c)) for c in est.covariates)...
    )
    positive = collect(Bool, columns.test_positive)
    rows = _strata_rows(collect(Tables.getcolumn(columns, est.strata)))
    strata = NamedTuple{(:x, :cases, :case_sum), Tuple{Matrix{Float64}, Int, Vector{Float64}}}[]
    for idx in values(rows)
        m = count(positive[idx])
        (m == 0 || m == length(idx)) && continue
        xs = x[idx, :]
        push!(strata, (x = xs, cases = m, case_sum = vec(sum(xs[positive[idx], :]; dims = 1))))
    end
    return strata
end

# Log likelihood, gradient and Hessian of one stratum. The recursion adds one
# person at a time to the sums over subsets of each size up to the number of
# cases, of the weight, the weight times the covariates and the weight times
# their outer product. The weights are scaled so that the sums stay within
# the range of a double for strata with hundreds of cases.
function _stratum_derivatives(s, beta)
    n, p = size(s.x)
    m = s.cases
    eta = s.x * beta
    centre = mean(eta)
    log_choose = loggamma(n + 1) - loggamma(m + 1) - loggamma(n - m + 1)
    shift = centre + log_choose / m
    w = exp.(eta .- shift)
    f = zeros(m + 1)
    g = zeros(m + 1, p)
    h = zeros(m + 1, p, p)
    f[1] = 1.0
    for i in 1:n
        xi = view(s.x, i, :)
        for k in min(i, m):-1:1
            for a in 1:p, b in 1:p
                h[k + 1, a, b] += w[i] * (
                    h[k, a, b] + xi[a] * g[k, b] + g[k, a] * xi[b] + xi[a] * xi[b] * f[k]
                )
            end
            for a in 1:p
                g[k + 1, a] += w[i] * (g[k, a] + xi[a] * f[k])
            end
            f[k + 1] += w[i] * f[k]
        end
    end
    mean_x = g[m + 1, :] ./ f[m + 1]
    second = h[m + 1, :, :] ./ f[m + 1]
    loglik = sum(s.case_sum .* beta) - (log(f[m + 1]) + m * shift)
    return (loglik, s.case_sum .- mean_x, -(second .- mean_x * mean_x'))
end

function _clogit_derivatives(strata, beta)
    p = length(beta)
    loglik, gradient, hessian = 0.0, zeros(p), zeros(p, p)
    for s in strata
        l, g, h = _stratum_derivatives(s, beta)
        loglik += l
        gradient .+= g
        hessian .+= h
    end
    return (loglik, gradient, hessian)
end

# Newton's method with step halving on the coefficients marked `free`, or
# `nothing` when the likelihood has no finite maximum.
function _clogit_newton(strata, beta, free)
    beta = copy(beta)
    loglik, gradient, hessian = _clogit_derivatives(strata, beta)
    for _ in 1:100
        any(free) || return beta
        step = zeros(length(beta))
        step[free] = (-hessian[free, free]) \ gradient[free]
        t = 1.0
        candidate = beta .+ step
        new = _clogit_derivatives(strata, candidate)
        while !(new[1] >= loglik) && t > 1.0e-10
            t /= 2
            candidate = beta .+ t .* step
            new = _clogit_derivatives(strata, candidate)
        end
        gain = new[1] - loglik
        beta, (loglik, gradient, hessian) = candidate, new
        maximum(abs, beta) > 30 && return nothing
        gain < 1.0e-12 && maximum(abs, step) * t < 1.0e-8 && return beta
    end
    return nothing
end

const _POSTERIOR_GRID = 401

# Quantiles of the posterior of the log odds ratio, on a grid over the range of
# the prior, with the other coefficients at their conditional maximum.
function _posterior_quantiles(est::ConditionalLogistic, data, probabilities)
    strata = _clogit_strata(est, data)
    isempty(strata) && return map(_ -> NaN, probabilities)
    lower, upper = _prior_range(est.prior)
    grid = range(lower, upper; length = _POSTERIOR_GRID)
    spacing = Float64(grid[2] - grid[1])
    p = length(est.covariates) + 1
    free = trues(p)
    free[1] = false
    beta = zeros(p)
    logpost = zeros(length(grid))
    for (i, theta) in enumerate(grid)
        beta[1] = theta
        fitted = _clogit_newton(strata, beta, free)
        fitted === nothing || (beta = fitted)
        logpost[i] = _clogit_derivatives(strata, beta)[1] + _log_prior(est.prior, theta)
    end
    density = exp.(logpost .- maximum(logpost))
    cumulative = [0.0; cumsum((density[1:(end - 1)] .+ density[2:end]) ./ 2 .* spacing)]
    cumulative ./= cumulative[end]
    return map(probabilities) do q
        k = clamp(searchsortedfirst(cumulative, q), 2, length(grid))
        span = cumulative[k] - cumulative[k - 1]
        frac = span > 0 ? (q - cumulative[k - 1]) / span : 0.5
        grid[k - 1] + frac * spacing
    end
end
