"""
    conditional_loglikelihood(data; strata, covariates = Symbol[]) -> Function

The exact conditional log-likelihood of stratified test-negative data, as a
function of the coefficient vector. It is the likelihood that
`survival::clogit(method = "exact")` maximises: within each stratum, the
probability of the observed set of test-positive participants given their
number.

`data` has the columns `vaccinated` and `test_positive`, the column named by
`strata` and the columns named by `covariates`. The coefficient vector has the
log odds ratio of vaccination first, then one coefficient per covariate in
order. Efficacy is `1 - exp(coefficient[1])`. Strata with only test-positive
or only test-negative participants hold no information and are left out; the
function is zero when no stratum remains.

The returned function accepts any real element type, so that automatic
differentiation, such as ForwardDiff.jl, gives its gradient and Hessian. Each
stratum denominator uses the recursion of Gail, Lubin and Rubinstein (1981),
scaled to keep strata with hundreds of cases within floating-point range.
Fitting is left to the caller: the documentation shows a maximum likelihood fit
with Optim.jl and a Bayesian fit with Turing.jl.
"""
function conditional_loglikelihood(data; strata::Symbol, covariates = Symbol[])
    groups = _clogit_strata(data, strata, collect(Symbol, covariates))
    return beta -> sum(s -> _stratum_loglikelihood(s, beta), groups; init = zero(eltype(beta)))
end

function _clogit_strata(data, strata::Symbol, covariates::Vector{Symbol})
    columns = Tables.columntable(data)
    x = hcat(
        Float64.(collect(Bool, columns.vaccinated)),
        (Float64.(Tables.getcolumn(columns, c)) for c in covariates)...
    )
    positive = collect(Bool, columns.test_positive)
    rows = _strata_rows(collect(Tables.getcolumn(columns, strata)))
    groups = NamedTuple{(:x, :cases, :case_sum), Tuple{Matrix{Float64}, Int, Vector{Float64}}}[]
    for idx in values(rows)
        m = count(positive[idx])
        (m == 0 || m == length(idx)) && continue
        xs = x[idx, :]
        push!(groups, (x = xs, cases = m, case_sum = vec(sum(xs[positive[idx], :]; dims = 1))))
    end
    return groups
end

# Log likelihood of one stratum (Gail, Lubin and Rubinstein 1981), with weights
# scaled to avoid overflow.
function _stratum_loglikelihood(s, beta)
    length(beta) == size(s.x, 2) ||
        throw(DimensionMismatch("expected $(size(s.x, 2)) coefficients, got $(length(beta))"))
    n, m = size(s.x, 1), s.cases
    eta = s.x * beta
    log_choose = loggamma(n + 1) - loggamma(m + 1) - loggamma(n - m + 1)
    shift = mean(eta) + log_choose / m
    w = exp.(eta .- shift)
    f = zeros(eltype(w), m + 1)
    f[1] = 1
    for i in 1:n, k in min(i, m):-1:1
        f[k + 1] += w[i] * f[k]
    end
    return dot(s.case_sum, beta) - (log(f[m + 1]) + m * shift)
end
