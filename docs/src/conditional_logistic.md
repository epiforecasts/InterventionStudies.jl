# Conditional logistic regression

For test-negative data in strata, such as sites, weeks or age bands, the odds of vaccination among test-positive over test-negative participants can be estimated within strata, with no parameter for the stratum itself. [`conditional_loglikelihood`](@ref) gives the exact conditional log-likelihood, the one that `survival::clogit(method = "exact")` maximises in R, as a function of the coefficient vector. Because the package supplies only the likelihood, any optimiser or sampler can use it. Each example below wraps its fit in a small estimator, which works with [`operating_characteristics`](@ref) like any other.

The data have one row per tested participant, with the columns `vaccinated` and `test_positive`, a stratum column and any covariates. The first coefficient is the log odds ratio of vaccination, followed by one for each covariate, and efficacy is one minus the odds ratio. Because the function accepts any real element type, ForwardDiff.jl can differentiate it.

The examples use data from a model with a different baseline odds of testing positive in each of 150 strata, a vaccine efficacy of 0.6 and an effect of age.

```@example clogit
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
first(data, 5)
```

## Maximum likelihood with Optim.jl

The estimator maximises the likelihood with Optim.jl, with gradients from ForwardDiff.jl, and takes the standard error of the log odds ratio from the inverse of the observed information. It returns `NaN` when the fit does not converge or the information matrix is not positive definite, as when no vaccinated participant tests positive.

```@example clogit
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

Over 20 simulated data sets, `operating_characteristics` shows how well the estimator recovers the true efficacy of 0.6:

```@example clogit
operating_characteristics(20; truth = 0.6, rng = StableRNG(3)) do rng
    estimate_effect(OptimConditionalLogistic(:stratum, [:age]), simulate_strata(rng))
end
```

## Bayesian fit with Wren.jl

Wren.jl takes the likelihood through a method of `logdensityof`, here for a small wrapper around the function that `conditional_loglikelihood` returns. The model puts a normal prior with standard deviation 1 on each coefficient and adds the log-likelihood with `@addloglikelihood`. It is sampled with `nuts`, which differentiates the likelihood with Enzyme.jl. The estimator reports the posterior median of efficacy with a central credible interval.

```@example clogit
using Wren, Enzyme

struct ConditionalLogisticLikelihood{F}
    loglik::F
end

Wren.logdensityof(l::ConditionalLogisticLikelihood, beta) = l.loglik(beta)

@wren function clogit_model(likelihood, p)
    beta ~ product_distribution(fill(Normal(0, 1), p))
    @addloglikelihood logdensityof(likelihood, beta)
end

struct WrenConditionalLogistic <: AbstractEstimator
    strata::Symbol
    covariates::Vector{Symbol}
    rng::AbstractRNG
end

function InterventionStudies.estimate_effect(est::WrenConditionalLogistic, data; level = 0.95)
    loglik = conditional_loglikelihood(data; strata = est.strata, covariates = est.covariates)
    model = clogit_model(ConditionalLogisticLikelihood(loglik), length(est.covariates) + 1)
    chain = nuts(est.rng, model, 1000; progress = false)
    efficacy = 1 .- exp.(vec(chain[@vn(beta[1])]))
    lower, effect, upper = quantile(efficacy, [(1 - level) / 2, 0.5, (1 + level) / 2])
    return (; effect, lower, upper)
end

estimate_effect(WrenConditionalLogistic(:stratum, [:age], StableRNG(2)), data)
```

The posterior median and interval agree with the Optim.jl estimate. The estimator works with `operating_characteristics` in the same way, at the cost of one sampler run for each simulated data set.
