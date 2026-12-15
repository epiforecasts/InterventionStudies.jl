using DataFrames
using DelimitedFiles
using Distributions
using ForwardDiff
using Optim
using ADTypes: AutoForwardDiff
using StableRNGs

# Exponential event times with a known hazard ratio, censored at a fixed time:
# the Cox estimate should recover one minus the hazard ratio.
function exponential_trial(rng; n, hazard, efficacy, follow_up)
    arm = [isodd(i) ? "intervention" : "control" for i in 1:n]
    rate = [a == "intervention" ? (1 - efficacy) * hazard : hazard for a in arm]
    t = rand.(rng, Exponential.(1 ./ rate))
    return DataFrame(arm = arm, time = min.(t, follow_up), event = t .<= follow_up)
end

@testset "Cox hazard ratio" begin
    rng = StableRNG(3)
    data = exponential_trial(rng; n = 20_000, hazard = 0.05, efficacy = 0.6, follow_up = 20.0)
    r = estimate_effect(CoxHazardRatio(), data)
    @test r.effect ≈ 0.6 atol = 0.02
    @test r.lower < r.effect < r.upper

    covered = count(1:400) do _
        d = exponential_trial(rng; n = 1000, hazard = 0.05, efficacy = 0.6, follow_up = 20.0)
        e = estimate_effect(CoxHazardRatio(), d)
        e.lower <= 0.6 <= e.upper
    end
    @test 0.92 <= covered / 400 <= 0.98

    no_cases = DataFrame(arm = ["intervention", "control"], time = [1.0, 0.5], event = [false, true])
    @test all(isnan, estimate_effect(CoxHazardRatio(), no_cases))
end

@testset "Cox against R's survival package" begin
    reference_dir = joinpath(@__DIR__, "reference")
    data = DataFrame(readdlm(joinpath(reference_dir, "cox_data.csv"), ',', Any; header = true)[1], [:arm, :time, :event, :stratum, :cluster])
    data.arm = replace.(string.(data.arm), "\"" => "")
    data.event = data.event .== 1
    ref = readdlm(joinpath(reference_dir, "cox_reference.csv"), ',', Any; header = true)[1]
    reference = Dict(replace(string(r[1]), "\"" => "") => (coef = Float64(r[2]), se = Float64(r[3])) for r in eachrow(ref))
    z = 1.959963984540054
    for (name, est) in (
            "plain" => CoxHazardRatio(),
            "strata" => CoxHazardRatio(strata = :stratum),
        )
        r = estimate_effect(est, data)
        @test r.effect ≈ 1 - exp(reference[name].coef) rtol = 1.0e-6
        @test r.lower ≈ 1 - exp(reference[name].coef + z * reference[name].se) rtol = 1.0e-6
        @test r.upper ≈ 1 - exp(reference[name].coef - z * reference[name].se) rtol = 1.0e-6
    end
end

@testset "Cox with delayed entry against R's survival package" begin
    reference_dir = joinpath(@__DIR__, "reference")
    raw = readdlm(joinpath(reference_dir, "cox_entry_data.csv"), ',', Any; header = true)[1]
    data = DataFrame(raw, [:entry, :time, :event, :arm, :cluster, :stratum])
    data.arm = replace.(string.(data.arm), "\"" => "")
    data.event = data.event .== 1
    ref = readdlm(joinpath(reference_dir, "cox_entry_reference.csv"), ',', Any; header = true)[1]
    reference = Dict(replace(string(r[1]), "\"" => "") => (coef = Float64(r[2]), se = Float64(r[3])) for r in eachrow(ref))
    z = 1.959963984540054
    for (name, est) in (
            "plain" => CoxHazardRatio(entry = :entry),
            "strata" => CoxHazardRatio(entry = :entry, strata = :stratum),
        )
        r = estimate_effect(est, data)
        @test r.effect ≈ 1 - exp(reference[name].coef) rtol = 1.0e-6
        @test r.lower ≈ 1 - exp(reference[name].coef + z * reference[name].se) rtol = 1.0e-6
    end
    bad = copy(data)
    bad.entry[1] = bad.time[1]
    @test_throws ArgumentError estimate_effect(CoxHazardRatio(entry = :entry), bad)
end

@testset "Cox robust variance against R's survival package" begin
    reference_dir = joinpath(@__DIR__, "reference")
    read_reference(file) = Dict(
        replace(string(r[1]), "\"" => "") => (coef = Float64(r[2]), se = Float64(r[3]))
            for r in eachrow(readdlm(joinpath(reference_dir, file), ',', Any; header = true)[1])
    )
    data = DataFrame(readdlm(joinpath(reference_dir, "cox_data.csv"), ',', Any; header = true)[1], [:arm, :time, :event, :stratum, :cluster])
    entry_data = DataFrame(readdlm(joinpath(reference_dir, "cox_entry_data.csv"), ',', Any; header = true)[1], [:entry, :time, :event, :arm, :cluster, :stratum])
    for d in (data, entry_data)
        d.arm = replace.(string.(d.arm), "\"" => "")
        d.event = d.event .== 1
    end
    # The fit of the documentation page: maximise the likelihood, then take the
    # sandwich variance from the cluster totals of the score residuals.
    function robust_fit(d; kwargs...)
        loglik = cox_loglikelihood(d; kwargs...)
        residuals = cox_score_residuals(d; cluster = :cluster, kwargs...)
        fit = optimize(b -> -loglik(only(b)), [0.0], Newton(); autodiff = AutoForwardDiff())
        beta = only(Optim.minimizer(fit))
        information = -ForwardDiff.derivative(b -> ForwardDiff.derivative(loglik, b), beta)
        return (beta = beta, se = sqrt(sum(abs2, residuals(beta))) / information, residuals = residuals)
    end
    reference = read_reference("cox_reference.csv")
    entry_reference = read_reference("cox_entry_reference.csv")
    for (fit, ref) in (
            robust_fit(data) => reference["cluster"],
            robust_fit(data; strata = :stratum) => reference["both"],
            robust_fit(entry_data; entry = :entry, strata = :stratum) => entry_reference["both"],
        )
        @test fit.beta ≈ ref.coef rtol = 1.0e-6
        @test fit.se ≈ ref.se rtol = 1.0e-6
        @test abs(sum(fit.residuals(fit.beta))) < 1.0e-6
    end
    @test length(cox_score_residuals(data; cluster = :cluster)(0.1)) == length(unique(data.cluster))
end

@testset "Cox log partial likelihood against R's survival package" begin
    reference_dir = joinpath(@__DIR__, "reference")
    read_reference(file) = Dict(
        replace(string(r[1]), "\"" => "") => (coef = Float64(r[2]), se = Float64(r[3]))
            for r in eachrow(readdlm(joinpath(reference_dir, file), ',', Any; header = true)[1])
    )
    data = DataFrame(readdlm(joinpath(reference_dir, "cox_data.csv"), ',', Any; header = true)[1], [:arm, :time, :event, :stratum, :cluster])
    entry_data = DataFrame(readdlm(joinpath(reference_dir, "cox_entry_data.csv"), ',', Any; header = true)[1], [:entry, :time, :event, :arm, :cluster, :stratum])
    for d in (data, entry_data)
        d.arm = replace.(string.(d.arm), "\"" => "")
        d.event = d.event .== 1
    end
    reference = read_reference("cox_reference.csv")
    entry_reference = read_reference("cox_entry_reference.csv")
    # At R's estimate the score is zero and the observed information is the
    # inverse of R's model-based variance.
    for (ll, ref) in (
            cox_loglikelihood(data) => reference["plain"],
            cox_loglikelihood(data; strata = :stratum) => reference["strata"],
            cox_loglikelihood(entry_data; entry = :entry) => entry_reference["plain"],
            cox_loglikelihood(entry_data; entry = :entry, strata = :stratum) => entry_reference["strata"],
        )
        score = ForwardDiff.derivative(ll, ref.coef)
        information = -ForwardDiff.derivative(b -> ForwardDiff.derivative(ll, b), ref.coef)
        @test abs(score / information) < 1.0e-6
        @test information ≈ 1 / ref.se^2 rtol = 1.0e-5
    end
    @test cox_loglikelihood(data)(0.2) isa Float64
    bad = copy(entry_data)
    bad.entry[1] = bad.time[1]
    @test_throws ArgumentError cox_loglikelihood(bad; entry = :entry)
end
