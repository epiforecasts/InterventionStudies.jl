# Conditional logistic regression

For test-negative data in strata, such as sites, weeks or age bands, the odds of vaccination among test-positive over test-negative participants can be estimated within strata, with no parameter for the stratum itself. [`conditional_loglikelihood`](@ref) gives the exact conditional log-likelihood, the one that `survival::clogit(method = "exact")` maximises in R, as a function of the coefficient vector. The package gives the likelihood and leaves the fitting to you, so that any optimiser or sampler can use it. Each example below wraps its fit in a small estimator, which works with [`operating_characteristics`](@ref) like any other.

The data have one row per tested participant, with the columns `vaccinated` and `test_positive`, a stratum column and any covariates. The first coefficient is the log odds ratio of vaccination, followed by one for each covariate, and efficacy is one minus the odds ratio. The function accepts any real element type, so ForwardDiff.jl differentiates it.

The examples use data from a model with a different baseline odds of testing positive in each of 150 strata, a vaccine efficacy of 0.6 and an effect of age.

```julia
using InterventionStudies, DataFrames, Distributions, StableRNGs, Random

function simulate_strata(rng; strata = 150, efficacy = 0.6)
    rows = DataFrame(stratum = Int[], vaccinated = Bool[], test_positive = Bool[], age = Float64[])
    for s in 1:strata
        n = rand(rng, 15:40)
        age = rand(rng, Normal(50, 15), n)
        vaccinated = rand(rng, n) .< 0.5
        baseline = rand(rng, Normal(-0.5, 1))
        logodds = baseline .+ log(1 - efficacy) .* vaccinated .+ 0.02 .* (age .- 50)
        positive = rand(rng, n) .< 1 ./ (1 .+ exp.(-logodds))
        append!(rows, DataFrame(; stratum = fill(s, n), vaccinated, test_positive = positive, age))
    end
    return rows
end

data = simulate_strata(StableRNG(1))
```

## Maximum likelihood with Optim.jl

The estimator maximises the likelihood with Optim.jl, with gradients from ForwardDiff.jl, and takes the standard error of the log odds ratio from the inverse of the observed information. It returns `NaN` when the fit does not converge or the information matrix is not positive definite, as when no vaccinated participant tests positive.

```julia
using InterventionStudies, Distributions, LinearAlgebra, Optim, ForwardDiff

struct OptimConditionalLogistic <: AbstractEstimator
    strata::Symbol
    covariates::Vector{Symbol}
end

function InterventionStudies.estimate_effect(est::OptimConditionalLogistic, data; level = 0.95)
    loglik = conditional_loglikelihood(data; strata = est.strata, covariates = est.covariates)
    negative(beta) = -loglik(beta)
    gradient!(g, beta) = ForwardDiff.gradient!(g, negative, beta)
    fit = optimize(negative, gradient!, zeros(length(est.covariates) + 1), BFGS())
    beta = Optim.minimizer(fit)
    information = ForwardDiff.hessian(negative, beta)
    if !Optim.converged(fit) || !isposdef(Symmetric(information))
        return (effect = NaN, lower = NaN, upper = NaN)
    end
    se = sqrt(inv(Symmetric(information))[1, 1])
    z = quantile(Normal(), (1 + level) / 2)
    return (
        effect = 1 - exp(beta[1]), lower = 1 - exp(beta[1] + z * se),
        upper = 1 - exp(beta[1] - z * se),
    )
end

estimate_effect(OptimConditionalLogistic(:stratum, [:age]), data)
```

This gives an efficacy of 0.57 (95% interval 0.50 to 0.63). Over 20 simulated data sets, `operating_characteristics` shows the estimator recovering the true efficacy of 0.6:

```julia
operating_characteristics(20; truth = 0.6, rng = StableRNG(3)) do rng
    estimate_effect(OptimConditionalLogistic(:stratum, [:age]), simulate_strata(rng))
end
```

The bias is -0.004, the root mean squared error 0.025 and the coverage 1.0.

## Bayesian fit with Turing.jl

The model puts a normal prior with standard deviation 1 on each coefficient and adds the conditional log-likelihood to the log density with `@addlogprob!`. The estimator reports the posterior median of efficacy with a central credible interval.

```julia
using Turing

@model function clogit_model(loglik, p)
    beta ~ filldist(Normal(0, 1), p)
    Turing.@addlogprob! loglik(beta)
end

struct TuringConditionalLogistic <: AbstractEstimator
    strata::Symbol
    covariates::Vector{Symbol}
    rng::AbstractRNG
end

function InterventionStudies.estimate_effect(est::TuringConditionalLogistic, data; level = 0.95)
    loglik = conditional_loglikelihood(data; strata = est.strata, covariates = est.covariates)
    model = clogit_model(loglik, length(est.covariates) + 1)
    chain = sample(est.rng, model, NUTS(), 1000; progress = false)
    efficacy = 1 .- exp.(vec(Array(chain[@varname(beta[1])])))
    lower, effect, upper = quantile(efficacy, [(1 - level) / 2, 0.5, (1 + level) / 2])
    return (; effect, lower, upper)
end

estimate_effect(TuringConditionalLogistic(:stratum, [:age], StableRNG(2)), data)
```

This gives a posterior median efficacy of 0.57 (95% credible interval 0.49 to 0.62). It works with `operating_characteristics` in the same way, at the cost of one sampler run for each simulated data set.
