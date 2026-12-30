using DataFrames
using DelimitedFiles: readdlm
using Distributions
using ForwardDiff
using Optim

# The maximum likelihood fit of the documentation: the coefficients and their
# covariance matrix from the inverse of the observed information.
function clogit_fit(data; strata, covariates = Symbol[])
    loglik = conditional_logistic_loglikelihood(data; strata, covariates)
    negative(b) = -loglik(b)
    gradient!(g, b) = ForwardDiff.gradient!(g, negative, b)
    fit = optimize(negative, gradient!, zeros(length(covariates) + 1), BFGS())
    coef = Optim.minimizer(fit)
    return (coef = coef, vcov = inv(ForwardDiff.hessian(negative, coef)), fit = fit)
end

# The likelihood by listing every set of test-positive participants in a stratum.
function brute_force_loglikelihood(data, beta; covariates = Symbol[])
    total = 0.0
    for stratum in unique(data.stratum)
        d = data[data.stratum .== stratum, :]
        m = count(d.test_positive)
        (m == 0 || m == nrow(d)) && continue
        x = hcat(Float64.(d.vaccinated), (Float64.(d[!, c]) for c in covariates)...)
        eta = x * beta
        subsets = filter(s -> count(s) == m, [Bool.(digits(i, base = 2, pad = nrow(d))) for i in 0:(2^nrow(d) - 1)])
        total += sum(eta[d.test_positive]) - log(sum(s -> exp(sum(eta[s])), subsets))
    end
    return total
end

@testset "conditional_logistic_loglikelihood against R's survival package" begin
    reference_dir = joinpath(@__DIR__, "reference")
    raw = readdlm(joinpath(reference_dir, "clogit_data.csv"), ',', Any; header = true)[1]
    data = DataFrame(
        stratum = Int.(raw[:, 1]), vaccinated = raw[:, 2] .== 1,
        test_positive = raw[:, 3] .== 1, age = Float64.(raw[:, 4])
    )
    ref = readdlm(joinpath(reference_dir, "clogit_reference.csv"), ',', Any; header = true)[1]
    reference = Dict(
        replace(string(r[1]), "\"" => "") => (coef = Float64(r[2]), se = Float64(r[3]))
            for r in eachrow(ref)
    )
    for (name, covariates) in (("plain", Symbol[]), ("adjusted", [:age]))
        fit = clogit_fit(data; strata = :stratum, covariates)
        @test fit.coef[1] ≈ reference[name].coef rtol = 1.0e-6
        @test sqrt(fit.vcov[1, 1]) ≈ reference[name].se rtol = 1.0e-6
    end
end

@testset "conditional_logistic_loglikelihood against a listing of the case sets" begin
    data = DataFrame(
        stratum = repeat(1:4; inner = 5),
        vaccinated = [1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0] .== 1,
        test_positive = [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0] .== 1,
        age = [30, 41, 52, 60, 20, 33, 45, 50, 61, 70, 25, 35, 45, 55, 65, 22, 32, 42, 52, 62.0]
    )
    loglik = conditional_logistic_loglikelihood(data; strata = :stratum, covariates = [:age])
    for beta in ([0.0, 0.0], [-0.7, 0.03], [1.2, -0.05])
        @test loglik(beta) ≈ brute_force_loglikelihood(data, beta; covariates = [:age])
    end
    @test_throws DimensionMismatch loglik([0.0])
end

@testset "conditional_logistic_loglikelihood is differentiable" begin
    data = DataFrame(
        stratum = repeat(1:5; inner = 4), vaccinated = repeat([true, false, true, false, false], 4),
        test_positive = repeat([true, true, false, false, false], 4)
    )
    loglik = conditional_logistic_loglikelihood(data; strata = :stratum)
    beta = [0.3]
    h = 1.0e-6
    @test only(ForwardDiff.gradient(loglik, beta)) ≈ (loglik([0.3 + h]) - loglik([0.3 - h])) / 2h rtol = 1.0e-6
    # No stratum holds information.
    none = DataFrame(stratum = [1, 1], vaccinated = [true, false], test_positive = [true, true])
    @test conditional_logistic_loglikelihood(none; strata = :stratum)([0.5]) == 0.0
end

@testset "conditional_logistic_loglikelihood with one case and one test-negative per stratum" begin
    # The conditional odds ratio is the ratio of discordant pairs.
    pairs = vcat(
        fill((true, false), 12), fill((false, true), 30),
        fill((true, true), 9), fill((false, false), 7)
    )
    data = DataFrame(
        stratum = repeat(1:length(pairs); inner = 2),
        vaccinated = reduce(vcat, [[p[1], p[2]] for p in pairs]),
        test_positive = repeat([true, false], length(pairs))
    )
    fit = clogit_fit(data; strata = :stratum)
    @test fit.coef[1] ≈ log(12 / 30) rtol = 1.0e-5
    @test sqrt(fit.vcov[1, 1]) ≈ sqrt(1 / 12 + 1 / 30) rtol = 1.0e-5
end

@testset "conditional_logistic_loglikelihood with large strata" begin
    # One stratum with hundreds of cases: the conditional distribution of the
    # number of vaccinated cases is non-central hypergeometric, and at the
    # estimate its mean is the observed number.
    n = 600
    v = [i % 3 == 0 for i in 1:n]
    pos = [i % 2 == 0 || i % 7 == 0 for i in 1:n]
    big = DataFrame(stratum = fill(1, n), vaccinated = v, test_positive = pos)
    theta = clogit_fit(big; strata = :stratum).coef[1]
    nv, cases, observed = count(v), count(pos), count(v .& pos)
    support = max(0, cases - (n - nv)):min(nv, cases)
    logchoose(n, k) = logpdf(Binomial(n, 0.5), k) + n * log(2)
    logw = [logchoose(nv, k) + logchoose(n - nv, cases - k) + k * theta for k in support]
    weights = exp.(logw .- maximum(logw))
    @test sum(support .* weights) / sum(weights) ≈ observed rtol = 1.0e-6
end
