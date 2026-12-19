using DataFrames
using DelimitedFiles
using Distributions: Gamma, Normal, logpdf
using ForwardDiff
using LinearAlgebra: Symmetric, logdet
using Optim
using ADTypes: AutoForwardDiff
using SpecialFunctions: loggamma

# The fits of the documentation page "Fitting a model to a study". For a
# variance, the log hazard ratio and log frailties maximise the likelihood
# penalised by the log density of the frailties; the log likelihood with the
# frailties integrated out is then the Laplace approximation for a log-normal
# frailty, and exact given the Breslow baseline for a gamma frailty.
function frailty_marginal(::typeof(log_normal_frailty_logpdf), loglik, theta, variance, hessian)
    n = loglik.n_clusters
    penalised = loglik(theta[1], theta[2:end]) + log_normal_frailty_logpdf(theta[2:end], variance)
    return penalised + n * log(2π) / 2 - logdet(Symmetric(-hessian[2:end, 2:end])) / 2
end

function frailty_marginal(::typeof(gamma_frailty_logpdf), loglik, theta, variance, hessian)
    shape = 1 / variance
    return loglik(theta[1], theta[2:end]) + sum(
        loggamma(shape + d) - loggamma(shape) + shape * log(shape) -
            (shape + d) * log(shape + d) + shape * b + d
            for (d, b) in zip(loglik.events, theta[2:end])
    )
end

function frailty_fit(logpdf, data; cluster, strata = nothing, entry = nothing)
    loglik = cox_frailty_loglikelihood(data; cluster, strata, entry)
    penalised(theta, variance) = loglik(theta[1], theta[2:end]) + logpdf(theta[2:end], variance)
    function inner(variance)
        fit = optimize(
            theta -> -penalised(theta, variance), zeros(loglik.n_clusters + 1), Newton(),
            Optim.Options(g_abstol = 1.0e-10); autodiff = AutoForwardDiff()
        )
        theta = Optim.minimizer(fit)
        hessian = ForwardDiff.hessian(t -> penalised(t, variance), theta)
        return theta, hessian
    end
    function marginal(log_variance)
        variance = exp(log_variance)
        theta, hessian = inner(variance)
        return frailty_marginal(logpdf, loglik, theta, variance, hessian)
    end
    search = optimize(l -> -marginal(l), log(1.0e-6), log(100.0); abs_tol = 1.0e-8, rel_tol = 1.0e-8)
    variance = exp(Optim.minimizer(search))
    theta, hessian = inner(variance)
    return (
        beta = theta[1], hessian, variance, loglik = -Optim.minimum(search),
        se = sqrt(inv(Symmetric(-hessian))[1, 1]),
    )
end

@testset "Cox log-likelihood with frailties" begin
    reference_dir = joinpath(@__DIR__, "reference")
    function read_data(file, columns)
        raw = readdlm(joinpath(reference_dir, file), ',', Any; header = true)[1]
        table = DataFrame(raw, columns)
        table.arm = replace.(string.(table.arm), "\"" => "")
        table.event = table.event .== 1
        return table
    end
    function read_reference(file)
        ref = readdlm(joinpath(reference_dir, file), ',', Any; header = true)[1]
        return Dict(
            replace(string(r[1]), "\"" => "") =>
                (coef = Float64(r[2]), se = Float64(r[3]), variance = Float64(r[4]), loglik = Float64(r[5]))
                for r in eachrow(ref)
        )
    end
    data = read_data("cox_data.csv", [:arm, :time, :event, :stratum, :cluster])
    entry = read_data("cox_entry_data.csv", [:entry, :time, :event, :arm, :cluster, :stratum])

    @testset "conditional likelihood" begin
        for (kwargs, d) in (
                ((;), data), ((; strata = :stratum), data),
                ((; entry = :entry), entry), ((; entry = :entry, strata = :stratum), entry),
            )
            ℓ = cox_frailty_loglikelihood(d; cluster = :cluster, kwargs...)
            @test ℓ.n_clusters == length(unique(d.cluster))
            @test ℓ.clusters == unique(d.cluster)
            @test sum(ℓ.events) == sum(d.event)
            # Without frailties it is the likelihood without a cluster.
            for beta in (-0.7, 0.0, 0.4)
                @test ℓ(beta, zeros(ℓ.n_clusters)) ≈ cox_loglikelihood(d; kwargs...)(beta)
            end
            # A constant log frailty cancels from the partial likelihood.
            @test ℓ(0.3, fill(0.8, ℓ.n_clusters)) ≈ ℓ(0.3, zeros(ℓ.n_clusters))
            @test_throws DimensionMismatch ℓ(0.3, zeros(ℓ.n_clusters + 1))
        end
        # Hand-computed: one stratum, two clusters, events at times 1 and 2.
        tiny = DataFrame(
            arm = ["control", "intervention", "control", "intervention"],
            time = [1.0, 2.0, 3.0, 3.0], event = [true, true, false, false],
            cluster = ["a", "a", "b", "b"],
        )
        ℓ = cox_frailty_loglikelihood(tiny; cluster = :cluster)
        beta, b = 0.2, [0.5, -0.3]
        at_one = exp(b[1]) + exp(beta + b[1]) + exp(b[2]) + exp(beta + b[2])
        at_two = exp(beta + b[1]) + exp(b[2]) + exp(beta + b[2])
        @test ℓ(beta, b) ≈ (b[1]) + (beta + b[1]) - log(at_one) - log(at_two)
    end

    @testset "gradient" begin
        for (kwargs, d) in (
                ((;), data), ((; strata = :stratum), data),
                ((; entry = :entry, strata = :stratum), entry),
            )
            ℓ = cox_frailty_loglikelihood(d; cluster = :cluster, kwargs...)
            n = ℓ.n_clusters
            theta = [-0.4; range(-0.6, 0.7; length = n)]
            gradient = zeros(n + 1)
            value = InterventionStudies.loglikelihood_gradient!(gradient, ℓ, theta[1], theta[2:end])
            @test value ≈ ℓ(theta[1], theta[2:end])
            @test gradient ≈ ForwardDiff.gradient(t -> ℓ(t[1], t[2:end]), theta)
            # The gradient takes dual numbers, so its Jacobian is the Hessian.
            hessian = ForwardDiff.jacobian(theta) do t
                g = similar(t)
                InterventionStudies.loglikelihood_gradient!(g, ℓ, t[1], t[2:end])
                return g
            end
            @test hessian ≈ ForwardDiff.hessian(t -> ℓ(t[1], t[2:end]), theta)
            @test_throws DimensionMismatch InterventionStudies.loglikelihood_gradient!(zeros(n), ℓ, 0.0, zeros(n))
            @test_throws DimensionMismatch InterventionStudies.loglikelihood_gradient!(gradient, ℓ, 0.0, zeros(n + 1))
        end
    end

    @testset "log densities" begin
        b = [-0.8, 0.1, 0.5, 1.3]
        for variance in (0.05, 0.5, 3.0)
            @test log_normal_frailty_logpdf(b, variance) ≈ sum(logpdf.(Normal(0, sqrt(variance)), b))
            # exp(b) is gamma with mean 1; the density of b has the Jacobian of the log.
            @test gamma_frailty_logpdf(b, variance) ≈
                sum(logpdf.(Gamma(1 / variance, variance), exp.(b)) .+ b)
        end
    end

    # The log-normal fits are checked against coxme, the gamma fits against
    # coxph of the survival package. Near its maximum the integrated likelihood
    # changes little with the variance. coxme stops its search for the variance
    # earlier than coxph, and its variances agree less closely.
    for (logpdf, file, variance_rtol) in (
            (log_normal_frailty_logpdf, "cox_frailty_reference.csv", 1.0e-3),
            (gamma_frailty_logpdf, "cox_gamma_frailty_reference.csv", 1.0e-5),
        )
        reference = read_reference(file)
        for (name, kwargs, d) in (
                ("frailty", (;), data),
                ("frailty_strata", (; strata = :stratum), data),
                ("frailty_entry", (; entry = :entry), entry),
            )
            fit = frailty_fit(logpdf, d; cluster = :cluster, kwargs...)
            @test fit.beta ≈ reference[name].coef atol = 1.0e-4
            @test fit.variance ≈ reference[name].variance rtol = variance_rtol
            @test fit.loglik ≈ reference[name].loglik atol = 1.0e-5
            if logpdf === log_normal_frailty_logpdf
                @test fit.se ≈ reference[name].se rtol = 1.0e-3
            else
                # coxph inverts the information with only the diagonal of the
                # block for the frailties. Doing the same here checks the
                # information, and the exact inverse differs.
                information = -fit.hessian
                sparse = [i == j || i == 1 || j == 1 ? information[i, j] : 0.0 for i in axes(information, 1), j in axes(information, 2)]
                @test sqrt(inv(Symmetric(sparse))[1, 1]) ≈ reference[name].se rtol = 1.0e-5
                @test !(fit.se ≈ reference[name].se)
            end
        end
    end
end
