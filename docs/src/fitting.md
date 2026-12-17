# Fitting a model to a study

InterventionStudies.jl computes the estimators that are a formula on counts, such as [`AttackRateRatio`](@ref) and [`TestNegativeOddsRatio`](@ref). A model that has to be fitted is better fitted by a package made for it. For a Cox model the package gives the likelihood, [`cox_loglikelihood`](@ref), and this page shows three ways to fit it, and how to allow for correlated outcomes within a cluster. Each fit is wrapped in a small estimator, a subtype of [`AbstractEstimator`](@ref) with a method of [`estimate_effect`](@ref), so that [`operating_characteristics`](@ref) can run it over many simulated trials.

## A trial at four sites

The trial below enrols 300 people at each of four sites, half of them into each arm. Each site has its own baseline hazard of infection, and the intervention reduces the hazard by 60%.

```@example fitting
using InterventionStudies, DataFrames, Distributions, StableRNGs, Statistics

function site_trial(rng; n_sites = 4, n_per_site = 300, efficacy = 0.6, follow_up = 30.0)
    data = DataFrame(site = Int[], arm = String[], time = Float64[], event = Bool[])
    for site in 1:n_sites
        hazard = rand(rng, Gamma(4, 0.01))
        for i in 1:n_per_site
            arm = isodd(i) ? "intervention" : "control"
            rate = arm == "intervention" ? (1 - efficacy) * hazard : hazard
            t = rand(rng, Exponential(1 / rate))
            push!(data, (site, arm, min(t, follow_up), t <= follow_up))
        end
    end
    return data
end

data = site_trial(StableRNG(1))
first(data, 3)
```

The two estimators fitted by maximum likelihood turn a log hazard ratio and its standard error into an efficacy with a Wald interval:

```@example fitting
function wald(beta, se, level)
    z = quantile(Normal(), (1 + level) / 2)
    return (effect = 1 - exp(beta), lower = 1 - exp(beta + z * se), upper = 1 - exp(beta - z * se))
end
nothing # hide
```

## Survival.jl

[Survival.jl](https://github.com/JuliaStats/Survival.jl) fits a Cox model with `coxph`, which takes no strata: the fit below has one baseline hazard for all four sites.

```@example fitting
using Survival, StatsModels

struct SurvivalCox <: AbstractEstimator end

function InterventionStudies.estimate_effect(::SurvivalCox, data; level = 0.95)
    d = DataFrame(
        event = EventTime.(data.time, data.event),
        intervention = Float64.(data.arm .== "intervention"),
    )
    model = coxph(@formula(event ~ intervention), d)
    return wald(only(coef(model)), only(stderror(model)), level)
end

estimate_effect(SurvivalCox(), data)
```

## Maximum likelihood with Optim.jl

[`cox_loglikelihood`](@ref) gives a function of the log hazard ratio, here with a baseline hazard for each site. [Optim.jl](https://github.com/JuliaNLSolvers/Optim.jl) maximises it, and the observed information from [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl) gives the standard error.

```@example fitting
using Optim, ForwardDiff
using ADTypes: AutoForwardDiff

struct MaximumLikelihoodCox <: AbstractEstimator
    strata::Symbol
end

function InterventionStudies.estimate_effect(est::MaximumLikelihoodCox, data; level = 0.95)
    loglik = cox_loglikelihood(data; strata = est.strata)
    fit = optimize(b -> -loglik(only(b)), [0.0], Newton(); autodiff = AutoForwardDiff())
    beta = only(Optim.minimizer(fit))
    information = -ForwardDiff.derivative(b -> ForwardDiff.derivative(loglik, b), beta)
    return wald(beta, 1 / sqrt(information), level)
end

estimate_effect(MaximumLikelihoodCox(:site), data)
```

## Checking proportional hazards

The Cox model assumes that the hazard ratio stays the same over follow-up. Protection that wanes or takes time to build breaks the assumption. [`cox_proportional_hazards_test`](@ref) tests this at the fitted log hazard ratio, as `cox.zph` of the R package survival does. Its default compares the scaled Schoenfeld residuals with one minus the Kaplan-Meier estimate of survival; [`RankTime`](@ref) or a function such as `log` give other scales of time.

```@example fitting
loglik = cox_loglikelihood(data; strata = :site)
fit = optimize(b -> -loglik(only(b)), [0.0], Newton(); autodiff = AutoForwardDiff())
cox_proportional_hazards_test(data, only(Optim.minimizer(fit)); strata = :site)
```

A small p-value is evidence that the hazard ratio changes over time.

## A robust standard error for clusters

When people in the same ring or community have correlated outcomes, the model-based standard error is too small. [`cox_score_residuals`](@ref) gives the score residuals of Lin and Wei summed within each cluster, as a function of the log hazard ratio. Their sandwich variance is the sum of the squared totals divided by the squared observed information.

```@example fitting
struct RobustCox <: AbstractEstimator
    cluster::Symbol
end

function InterventionStudies.estimate_effect(est::RobustCox, data; level = 0.95)
    loglik = cox_loglikelihood(data)
    residuals = cox_score_residuals(data; cluster = est.cluster)
    fit = optimize(b -> -loglik(only(b)), [0.0], Newton(); autodiff = AutoForwardDiff())
    beta = only(Optim.minimizer(fit))
    information = -ForwardDiff.derivative(b -> ForwardDiff.derivative(loglik, b), beta)
    return wald(beta, sqrt(sum(abs2, residuals(beta))) / information, level)
end
nothing # hide
```

Both `strata` and `entry` can be given to the two functions alike. The trial below randomises twenty communities. The hazard varies between them, so outcomes within a community are correlated.

```@example fitting
function community_trial(rng; n_communities = 20, n_per_community = 60, efficacy = 0.6, follow_up = 30.0)
    data = DataFrame(community = Int[], arm = String[], time = Float64[], event = Bool[])
    for community in 1:n_communities
        hazard = rand(rng, Gamma(2, 0.01))
        arm = isodd(community) ? "intervention" : "control"
        rate = arm == "intervention" ? (1 - efficacy) * hazard : hazard
        for _ in 1:n_per_community
            t = rand(rng, Exponential(1 / rate))
            push!(data, (community, arm, min(t, follow_up), t <= follow_up))
        end
    end
    return data
end

communities = community_trial(StableRNG(2))
DataFrame(
    standard_error = ["model-based", "robust"],
    estimate = [
        estimate_effect(CoxHazardRatio(), communities),
        estimate_effect(RobustCox(:community), communities),
    ],
)
```

The robust interval is wider.

## Bayesian inference with Turing.jl

The same likelihood enters a [Turing.jl](https://turinglang.org) model through `@addlogprob!`, with a prior on the log hazard ratio. The estimate is the posterior median of the efficacy, with a credible interval from the quantiles of the posterior.

```@example fitting
using Turing

@model function cox_model(loglik, prior)
    beta ~ prior
    Turing.@addlogprob! loglik(beta)
end

struct BayesianCox{P <: UnivariateDistribution} <: AbstractEstimator
    strata::Symbol
    prior::P
end

function InterventionStudies.estimate_effect(est::BayesianCox, data; level = 0.95)
    loglik = cox_loglikelihood(data; strata = est.strata)
    chain = sample(cox_model(loglik, est.prior), NUTS(), 1000; progress = false)
    efficacy = 1 .- exp.(vec(chain[:beta]))
    tail = (1 - level) / 2
    return (effect = median(efficacy), lower = quantile(efficacy, tail), upper = quantile(efficacy, 1 - tail))
end

estimate_effect(BayesianCox(:site, Normal(0, 1)), data)
```

## A frailty shared within a cluster

Instead of a robust standard error, a random effect for each cluster, a frailty, can model the correlation: each cluster multiplies the hazard by a frailty drawn from a law with mean one and a variance estimated from the data. [`cox_frailty_loglikelihood`](@ref) gives the log partial likelihood conditional on the log frailties, as a function `ℓ(beta, b)`, with one element of `b` for each cluster. [`log_normal_frailty_logpdf`](@ref) and [`gamma_frailty_logpdf`](@ref) give the log density of the log frailties under each law.

For a given variance, Optim.jl finds the log hazard ratio and the log frailties that maximise the likelihood plus the log density of the frailties. The log likelihood with the frailties integrated out follows from that maximum: for a log-normal frailty it is the Laplace approximation (Ripatti and Palmgren, 2000), as in the R package coxme, and for a gamma frailty it is exact given the Breslow estimate of the baseline hazard (Therneau, Grambsch and Pankratz, 2003), as in `frailty` of the R package survival. A second search over the log variance maximises it. The standard error of the log hazard ratio comes from the information at the maximum for the best variance.

```@example fitting
using LinearAlgebra: Symmetric, logdet
using SpecialFunctions: loggamma

function integrated_loglikelihood(::typeof(log_normal_frailty_logpdf), ℓ, theta, variance, hessian)
    b = theta[2:end]
    return ℓ(theta[1], b) + log_normal_frailty_logpdf(b, variance) +
        length(b) * log(2π) / 2 - logdet(Symmetric(-hessian[2:end, 2:end])) / 2
end

function integrated_loglikelihood(::typeof(gamma_frailty_logpdf), ℓ, theta, variance, hessian)
    shape = 1 / variance
    return ℓ(theta[1], theta[2:end]) + sum(
        loggamma(shape + d) - loggamma(shape) + shape * log(shape) -
            (shape + d) * log(shape + d) + shape * b + d
            for (d, b) in zip(ℓ.events, theta[2:end])
    )
end

struct FrailtyCox{F <: Function} <: AbstractEstimator
    cluster::Symbol
    logpdf::F
end

function InterventionStudies.estimate_effect(est::FrailtyCox, data; level = 0.95)
    ℓ = cox_frailty_loglikelihood(data; cluster = est.cluster)
    penalised(theta, variance) = ℓ(theta[1], theta[2:end]) + est.logpdf(theta[2:end], variance)
    function maximise(variance)
        fit = optimize(
            theta -> -penalised(theta, variance), zeros(ℓ.n_clusters + 1), Newton(),
            Optim.Options(g_abstol = 1.0e-10); autodiff = AutoForwardDiff()
        )
        theta = Optim.minimizer(fit)
        return theta, ForwardDiff.hessian(t -> penalised(t, variance), theta)
    end
    function integrated(log_variance)
        theta, hessian = maximise(exp(log_variance))
        return integrated_loglikelihood(est.logpdf, ℓ, theta, exp(log_variance), hessian)
    end
    search = optimize(l -> -integrated(l), log(1.0e-6), log(100.0); abs_tol = 1.0e-8, rel_tol = 1.0e-8)
    theta, hessian = maximise(exp(Optim.minimizer(search)))
    return wald(theta[1], sqrt(inv(Symmetric(-hessian))[1, 1]), level)
end

DataFrame(
    frailty = ["none", "robust", "log-normal", "gamma"],
    estimate = [
        estimate_effect(CoxHazardRatio(), communities),
        estimate_effect(RobustCox(:community), communities),
        estimate_effect(FrailtyCox(:community, log_normal_frailty_logpdf), communities),
        estimate_effect(FrailtyCox(:community, gamma_frailty_logpdf), communities),
    ],
)
```

Both frailties widen the interval compared with the model without one. `cox_frailty_loglikelihood` takes `strata` and `entry` like the other likelihoods.

In Turing.jl the log frailties and the variance are parameters of the model, and the posterior integrates the frailties out. The log density of the frailties enters through `@addlogprob!`; with a flat prior on the log frailties it is their only prior.

```@example fitting
@model function frailty_cox_model(ℓ, prior, logpdf)
    beta ~ prior
    variance ~ Exponential(1)
    b ~ filldist(Turing.Flat(), ℓ.n_clusters)
    Turing.@addlogprob! ℓ(beta, b) + logpdf(b, variance)
end

struct BayesianFrailtyCox{P <: UnivariateDistribution, F <: Function} <: AbstractEstimator
    cluster::Symbol
    prior::P
    logpdf::F
end

function InterventionStudies.estimate_effect(est::BayesianFrailtyCox, data; level = 0.95)
    ℓ = cox_frailty_loglikelihood(data; cluster = est.cluster)
    chain = sample(frailty_cox_model(ℓ, est.prior, est.logpdf), NUTS(), 1000; progress = false)
    efficacy = 1 .- exp.(vec(chain[:beta]))
    tail = (1 - level) / 2
    return (effect = median(efficacy), lower = quantile(efficacy, tail), upper = quantile(efficacy, 1 - tail))
end

estimate_effect(BayesianFrailtyCox(:community, Normal(0, 1), log_normal_frailty_logpdf), communities)
```

The `coxph` of Survival.jl has no frailty term. Once it fits frailties, it can stand beside these fits.

## Comparing the fits over many trials

[`operating_characteristics`](@ref) runs each estimator on simulated trials and reports its bias, root mean squared error, interval coverage and power for the true efficacy of 0.6.

```@example fitting
estimators = [
    "Survival.jl, no strata" => SurvivalCox(),
    "Optim.jl, strata" => MaximumLikelihoodCox(:site),
    "Turing.jl, strata" => BayesianCox(:site, Normal(0, 1)),
]
results = DataFrame(
    [
        (; fit = name, operating_characteristics(rng -> estimate_effect(est, site_trial(rng)), 100;
            truth = 0.6, rng = StableRNG(3))...)
        for (name, est) in estimators
    ]
)
```

The fit without strata is biased towards no effect, and its interval covers the true efficacy less often than the nominal 95%: pooling sites with different baseline hazards attenuates the hazard ratio of a Cox model. Both fits with a baseline hazard for each site recover the efficacy.

## Infections found by serology

When most infections are found at a blood test some time after they happen, each infection time is known only to lie between two tests. [`serology_data`](@ref) turns trial data into such intervals, and [`interval_cox_loglikelihood`](@ref) gives the likelihood of a Cox model for them. Besides the log hazard ratio, that likelihood has a non-negative mass for each step in the baseline cumulative hazard, here one for each test interval at each site. Below, every infection in the trial above is found at the next of three tests, ten days apart.

```@example fitting
data.symptomatic .= false
serology = serology_data(data, [10.0, 20.0, 30.0])
loglik = interval_cox_loglikelihood(serology; strata = :site)
loglik.n_masses
```

In Turing.jl the masses get a prior of their own, here exponential with mean one, which is wide for the cumulative hazard of a ten-day interval.

```@example fitting
@model function interval_cox_model(loglik, prior)
    beta ~ prior
    masses ~ filldist(Exponential(1), loglik.n_masses)
    Turing.@addlogprob! loglik(beta, masses)
end

struct BayesianIntervalCox{P <: UnivariateDistribution} <: AbstractEstimator
    strata::Symbol
    prior::P
end

function InterventionStudies.estimate_effect(est::BayesianIntervalCox, data; level = 0.95)
    loglik = interval_cox_loglikelihood(data; strata = est.strata)
    chain = sample(interval_cox_model(loglik, est.prior), NUTS(), 1000; progress = false)
    efficacy = 1 .- exp.(vec(chain[:beta]))
    tail = (1 - level) / 2
    return (effect = median(efficacy), lower = quantile(efficacy, tail), upper = quantile(efficacy, 1 - tail))
end

estimate_effect(BayesianIntervalCox(:site, Normal(0, 1)), serology)
```

With the infection times known only to ten days, the estimate and its interval are close to those of the fit with exact times, `BayesianCox` above.

```@example fitting
estimate_effect(BayesianCox(:site, Normal(0, 1)), data)
```

For a trial with many masses, as when each person has their own test times, [`InterventionStudies.loglikelihood_gradient!`](@ref) gives the gradient far faster than automatic differentiation can.
