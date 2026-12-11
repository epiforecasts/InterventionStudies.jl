using DataFrames
using DelimitedFiles: readdlm
using Distributions

@testset "ConditionalLogistic against R's survival package" begin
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
    z = quantile(Normal(), 0.975)
    for (name, covariates) in (("plain", Symbol[]), ("adjusted", [:age]))
        est = ConditionalLogistic(; strata = :stratum, covariates)
        r = estimate_effect(est, data)
        @test r.effect ≈ 1 - exp(reference[name].coef) rtol = 1.0e-6
        @test r.lower ≈ 1 - exp(reference[name].coef + z * reference[name].se) rtol = 1.0e-6
        @test r.upper ≈ 1 - exp(reference[name].coef - z * reference[name].se) rtol = 1.0e-6
    end
end

@testset "ConditionalLogistic with one case and one test-negative per stratum" begin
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
    r = estimate_effect(ConditionalLogistic(; strata = :stratum), data)
    @test r.effect ≈ 1 - 12 / 30
    se = sqrt(1 / 12 + 1 / 30)
    @test r.lower ≈ 1 - 12 / 30 * exp(1.959963984540054 * se)
end

@testset "ConditionalLogistic with large strata and priors" begin
    # One stratum with hundreds of cases: the conditional distribution of the
    # number of vaccinated cases is non-central hypergeometric, and at the
    # estimate its mean is the observed number.
    n = 600
    v = [i % 3 == 0 for i in 1:n]
    pos = [i % 2 == 0 || i % 7 == 0 for i in 1:n]
    big = DataFrame(stratum = fill(1, n), vaccinated = v, test_positive = pos)
    r = estimate_effect(ConditionalLogistic(; strata = :stratum), big)
    theta = log(1 - r.effect)
    nv, cases, observed = count(v), count(pos), count(v .& pos)
    support = max(0, cases - (n - nv)):min(nv, cases)
    logchoose(n, k) = logpdf(Binomial(n, 0.5), k) + n * log(2)
    logw = [logchoose(nv, k) + logchoose(n - nv, cases - k) + k * theta for k in support]
    weights = exp.(logw .- maximum(logw))
    @test sum(support .* weights) / sum(weights) ≈ observed rtol = 1.0e-6

    # No vaccinated person tests positive: no maximum likelihood estimate, but
    # the posterior is finite.
    none = DataFrame(
        stratum = repeat(1:10; inner = 4),
        vaccinated = repeat([true, true, false, false], 10),
        test_positive = repeat([false, false, true, false], 10)
    )
    @test all(isnan, estimate_effect(ConditionalLogistic(; strata = :stratum), none))
    for prior in (NormalPrior(1.0), UniformOddsRatioPrior(0.01, 100))
        r = estimate_effect(ConditionalLogistic(; strata = :stratum, prior), none)
        @test 0 < r.lower < r.effect < r.upper < 1
    end

    # A wide normal prior leaves the posterior median near the estimate.
    base = DataFrame(
        stratum = repeat(1:60; inner = 2),
        vaccinated = [i % 5 == 0 || i % 4 == 1 for i in 1:120],
        test_positive = repeat([true, false], 60)
    )
    mle = estimate_effect(ConditionalLogistic(; strata = :stratum), base)
    post = estimate_effect(ConditionalLogistic(; strata = :stratum, prior = NormalPrior(50.0)), base)
    @test log(1 - post.effect) ≈ log(1 - mle.effect) atol = 0.1

    no_information = DataFrame(stratum = [1, 1], vaccinated = [true, false], test_positive = [true, true])
    @test all(isnan, estimate_effect(ConditionalLogistic(; strata = :stratum), no_information))
    @test_throws ArgumentError NormalPrior(0)
    @test_throws ArgumentError UniformOddsRatioPrior(2, 1)
end

@testset "ConditionalLogistic with a covariate collinear with vaccination" begin
    data = DataFrame(
        stratum = repeat(1:6; inner = 4), vaccinated = repeat([true, false, true, false], 6),
        test_positive = repeat([true, true, false, false], 6)
    )
    data.vaccinated[[1, 5, 9]] .= false
    data.dose = Float64.(data.vaccinated)
    est = ConditionalLogistic(; strata = :stratum, covariates = [:dose])
    @test isequal(InterventionStudies.log_ratio_se(est, data), (NaN, NaN))
    @test isnan(estimate_effect(est, data).effect)
end

@testset "ConditionalLogistic input checks" begin
    data = DataFrame(stratum = [1, 1], vaccinated = [true, false], test_positive = [true, true])
    @test_throws ArgumentError estimate_effect(ConditionalLogistic(; strata = :stratum), data; level = 1.5)
    prior_est = ConditionalLogistic(; strata = :stratum, prior = NormalPrior(1.0))
    @test_throws ArgumentError InterventionStudies.log_ratio_se(prior_est, data)
    # A stratum without both test-positive and test-negative people gives no posterior.
    @test all(isnan, estimate_effect(prior_est, data))
end
