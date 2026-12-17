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

@testset "Cox test of proportional hazards against R's survival package" begin
    reference_dir = joinpath(@__DIR__, "reference")
    read_data(file, names) = DataFrame(
        readdlm(joinpath(reference_dir, file), ',', Any; header = true)[1], names
    )
    datasets = Dict(
        "waning" => read_data("cox_zph_data.csv", [:arm, :time, :event, :stratum]),
        "plain" => read_data("cox_data.csv", [:arm, :time, :event, :stratum, :cluster]),
        "entry" => read_data("cox_entry_data.csv", [:entry, :time, :event, :arm, :cluster, :stratum]),
    )
    for d in values(datasets)
        d.arm = replace.(string.(d.arm), "\"" => "")
        d.event = d.event .== 1
    end
    fits = Dict(
        "waning" => ("waning", (;)), "waning_strata" => ("waning", (; strata = :stratum)),
        "plain" => ("plain", (;)), "strata" => ("plain", (; strata = :stratum)),
        "entry" => ("entry", (; entry = :entry)),
        "entry_strata" => ("entry", (; entry = :entry, strata = :stratum)),
    )
    transforms = Dict(
        "km" => KaplanMeierTime(), "rank" => RankTime(), "identity" => identity, "log" => log
    )
    unquote(s) = replace(string(s), "\"" => "")
    reference = readdlm(joinpath(reference_dir, "cox_zph_reference.csv"), ',', Any; header = true)[1]
    @test size(reference, 1) == 22
    for row in eachrow(reference)
        name, kwargs = fits[unquote(row[1])]
        data = datasets[name]
        loglik = cox_loglikelihood(data; kwargs...)
        fit = optimize(b -> -loglik(only(b)), [0.0], Newton(); autodiff = AutoForwardDiff())
        beta = only(Optim.minimizer(fit))
        @test beta ≈ row[3] rtol = 1.0e-6
        # The statistic of R is at its own fitted beta: a small statistic moves
        # with differences in beta below the tolerance of either fit.
        transform = transforms[unquote(row[2])]
        @test cox_proportional_hazards_test(data, beta; transform, kwargs...).statistic ≈ row[4] rtol = 1.0e-4
        test = cox_proportional_hazards_test(data, row[3]; transform, kwargs...)
        @test test.statistic ≈ row[4] rtol = 1.0e-6
        @test test.df == row[5]
        @test test.p_value ≈ row[6] rtol = 1.0e-6
    end
end

@testset "Cox test of proportional hazards, safeguards" begin
    data = DataFrame(
        arm = ["intervention", "intervention", "intervention", "control", "control"],
        time = [1.0, 3.0, 4.0, 1.0, 2.0], event = [true, true, false, true, false]
    )
    # Both arms are at risk only at time 1, where the maximum is at 3/2 times
    # the risk of 1/2.
    beta = log(2 / 3)
    @test cox_loglikelihood(data)(beta) > max(cox_loglikelihood(data)(beta - 0.01), cox_loglikelihood(data)(beta + 0.01))
    @test_throws ArgumentError cox_proportional_hazards_test(data, beta + 0.1)
    # With no events there is no score to check, and only the finite check
    # rejects beta.
    no_events = DataFrame(arm = ["intervention", "control"], time = [1.0, 2.0], event = [false, false])
    @test_throws ArgumentError cox_proportional_hazards_test(no_events, Inf)
    # With a single informative time, the transformed time cannot vary and the
    # test has no information.
    for transform in (KaplanMeierTime(), RankTime(), identity)
        @test all(isnan, cox_proportional_hazards_test(data, beta + 1.0e-9; transform)[[:statistic, :p_value]])
    end
end
