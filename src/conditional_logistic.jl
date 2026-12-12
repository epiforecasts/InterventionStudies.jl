"""
    ConditionalLogistic(; strata, covariates = Symbol[])

Efficacy as one minus the odds ratio of vaccination, from the exact
conditional likelihood within strata (as `survival::clogit(method = "exact")`).
Strata with only test-positive or only test-negative people are dropped.

`strata` names the stratum column and `covariates` the columns of further
variables. The estimate is the conditional maximum likelihood estimate with a
Wald interval, and is `NaN` when there is no finite maximum, for example when
no vaccinated participant tests positive.
"""
struct ConditionalLogistic <: AbstractEstimator
    strata::Symbol
    covariates::Vector{Symbol}
end

function ConditionalLogistic(; strata::Symbol, covariates = Symbol[])
    return ConditionalLogistic(strata, collect(Symbol, covariates))
end

"""
    estimate_effect(estimator::ConditionalLogistic, data; level = 0.95)

Estimate efficacy from test-negative data with the columns `vaccinated` and
`test_positive`, the stratum column and any covariates. Returns
`(effect, lower, upper)`, all `NaN` when there is no finite estimate.
"""
function estimate_effect(est::ConditionalLogistic, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    return _effect_interval(log_ratio_se(est, data)..., level)
end

function log_ratio_se(est::ConditionalLogistic, data)
    strata = _clogit_strata(est, data)
    isempty(strata) && return (NaN, NaN)
    p = length(est.covariates) + 1
    beta = _clogit_newton(strata, zeros(p), trues(p))
    beta === nothing && return (NaN, NaN)
    _, _, hessian = _clogit_derivatives(strata, beta)
    information = cholesky(Symmetric(-hessian); check = false)
    issuccess(information) || return (NaN, NaN)
    return (beta[1], sqrt(inv(information)[1, 1]))
end

function _clogit_strata(est::ConditionalLogistic, data)
    columns = Tables.columntable(data)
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

# Log likelihood, gradient and Hessian of one stratum (Gail, Lubin and
# Rubinstein 1981), with weights scaled to avoid overflow.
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

# Newton's method with step halving on the `free` coefficients; `nothing` if
# there is no finite maximum.
function _clogit_newton(strata, beta, free)
    beta = copy(beta)
    loglik, gradient, hessian = _clogit_derivatives(strata, beta)
    for _ in 1:100
        any(free) || return beta
        step = zeros(length(beta))
        try
            step[free] = (-hessian[free, free]) \ gradient[free]
        catch err
            err isa SingularException || err isa LAPACKException || rethrow()
            return nothing
        end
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
