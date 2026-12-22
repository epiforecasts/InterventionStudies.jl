# Conditional logistic regression

For test-negative data in strata, such as sites, weeks or age bands, the odds of vaccination among test-positive over test-negative participants can be estimated within strata, with no parameter for the stratum itself. [`conditional_logistic_loglikelihood`](@ref) gives the exact conditional log-likelihood, the one that `survival::clogit(method = "exact")` maximises in R, as a function of the coefficient vector. Because the package supplies only the likelihood, any optimiser or sampler can use it. Each example below wraps its fit in a small estimator, which works with [`operating_characteristics`](@ref) like any other.

The data have one row per tested participant, with the columns `vaccinated` and `test_positive`, a stratum column and any covariates. The first coefficient is the log odds ratio of vaccination, followed by one for each covariate, and efficacy is one minus the odds ratio. Because the function accepts any real element type, ForwardDiff.jl can differentiate it.

The examples use the tests of an outbreak in a population of 3000 with a vaccine of efficacy 0.6 given to half of it. [`test_negative_data`](@ref) draws the tests, each person is given one of 30 strata and an age, and [`match_test_negatives`](@ref) pairs each case with up to four test-negatives of its stratum. The estimator takes the column `matched_set` as its stratum.

```@example clogit
using EpiBranch, InterventionStudies, DataFrames, Distributions, StableRNGs, Random

outbreak = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])
vaccinated = ModelSpec(outbreak; interventions = [MassVaccination(; eligibility_time = 0.0,
    coverage = 0.5, leaky_efficacy = 0.6)])

function matched_data(rng; strata = 30)
    table = person_table(simulate(vaccinated; n_initial = 10, rng))
    table.stratum = rand(rng, 1:strata, nrow(table))
    table.age = rand(rng, Normal(50, 15), nrow(table))
    tests = test_negative_data(rng, table; other_illness = 0.005, end_of_follow_up = 100.0,
        exclude = :index, columns = (:stratum, :age))
    return match_test_negatives(rng, tests; strata = :stratum, ratio = 4)
end

data = matched_data(StableRNG(1))
first(data, 5)
```

With most people infected, the odds ratio gives an efficacy below the hazard reduction of 0.6, as [the planning page](planning.md) shows.

## Maximum likelihood with Optim.jl

The estimator maximises the likelihood with Optim.jl, with gradients from ForwardDiff.jl, and takes the standard error of the log odds ratio from the inverse of the observed information. It returns `NaN` when the fit does not converge or the information matrix is not positive definite, as when no vaccinated participant tests positive.

```@example clogit
using InterventionStudies, Distributions, LinearAlgebra, Optim, ForwardDiff

struct OptimConditionalLogistic <: AbstractEstimator
    strata::Symbol
    covariates::Vector{Symbol}
end

function InterventionStudies.estimate_effect(est::OptimConditionalLogistic, data; level = 0.95)
    loglik = conditional_logistic_loglikelihood(data; strata = est.strata, covariates = est.covariates)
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

estimate_effect(OptimConditionalLogistic(:matched_set, [:age]), data)
```

Over 20 simulated data sets, `operating_characteristics` compares the estimator with the hazard reduction of 0.6. The estimates fall below it, as expected for an odds ratio when most people are infected:

```@example clogit
operating_characteristics(20; truth = 0.6, rng = StableRNG(3)) do rng
    estimate_effect(OptimConditionalLogistic(:matched_set, [:age]), matched_data(rng))
end
```

## Bayesian fit with Wren.jl

Wren.jl reads the likelihood from a method of `logdensityof`. Here the method belongs to a small wrapper around the function returned by `conditional_logistic_loglikelihood`. The model puts a normal prior with standard deviation 1 on each coefficient and adds the log-likelihood with `@addloglikelihood`. `nuts` samples it and uses Enzyme.jl to differentiate the likelihood. The estimator reports the posterior median of efficacy with a central credible interval.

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
    loglik = conditional_logistic_loglikelihood(data; strata = est.strata, covariates = est.covariates)
    model = clogit_model(ConditionalLogisticLikelihood(loglik), length(est.covariates) + 1)
    chain = nuts(est.rng, model, 1000; progress = false)
    efficacy = 1 .- exp.(vec(chain[@vn(beta[1])]))
    lower, effect, upper = quantile(efficacy, [(1 - level) / 2, 0.5, (1 + level) / 2])
    return (; effect, lower, upper)
end

estimate_effect(WrenConditionalLogistic(:matched_set, [:age], StableRNG(2)), data)
```

The estimator works with `operating_characteristics` in the same way, but each simulated data set needs its own sampler run.
