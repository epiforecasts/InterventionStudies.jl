using DataFrames
using DelimitedFiles
using InterventionStudies: Tables
using LinearAlgebra: Symmetric

@testset "Cox with a frailty against R" begin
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
    z = 1.959963984540054
    # The log-normal fits are checked against coxme, the gamma fits against
    # coxph of the survival package. Near its maximum the integrated likelihood
    # changes little with the variance. coxme stops its search for the variance
    # earlier than coxph, and its variances agree less closely.
    for (frailty, file, variance_rtol) in (
            (LogNormalFrailty(:cluster), "cox_frailty_reference.csv", 1.0e-3),
            (GammaFrailty(:cluster), "cox_gamma_frailty_reference.csv", 1.0e-5),
        )
        reference = read_reference(file)
        for (name, est, d) in (
                ("frailty", CoxHazardRatio(; frailty), data),
                ("frailty_strata", CoxHazardRatio(; strata = :stratum, frailty), data),
                ("frailty_entry", CoxHazardRatio(; entry = :entry, frailty), entry),
            )
            columns = Tables.columntable(d)
            x = columns.arm .== "intervention"
            strata = InterventionStudies._strata_rows(
                InterventionStudies._groups(columns, est.strata, length(x))
            )
            start = est.entry === nothing ? fill(-Inf, length(x)) : Float64.(columns.entry)
            time = Float64.(columns.time)
            fit = InterventionStudies.fit_frailty(
                frailty, strata, x, start, time, columns.event, columns.cluster
            )
            @test fit.beta ≈ reference[name].coef atol = 1.0e-4
            @test fit.variance ≈ reference[name].variance rtol = variance_rtol
            @test fit.loglik ≈ reference[name].loglik atol = 1.0e-5
            if frailty isa LogNormalFrailty
                @test fit.se ≈ reference[name].se rtol = 1.0e-3
            else
                # coxph inverts the information with only the diagonal of the
                # block for the frailties. Doing the same here checks the
                # information, and the exact inverse differs.
                clusters = unique(columns.cluster)
                number = Dict(c => k for (k, c) in pairs(clusters))
                cluster = [number[c] for c in columns.cluster]
                sets = InterventionStudies._cluster_risk_sets(strata, x, start, time, columns.event, cluster)
                events = zeros(length(clusters))
                foreach(i -> columns.event[i] && (events[cluster[i]] += 1), eachindex(cluster))
                theta = zeros(length(clusters) + 1)
                information = InterventionStudies._penalised_fit!(
                    frailty, theta, fit.variance, sets, Float64(sum(columns.event .& x)), events
                ).information
                sparse = [i == j || i == 1 || j == 1 ? information[i, j] : 0.0 for i in axes(information, 1), j in axes(information, 2)]
                @test sqrt(inv(Symmetric(sparse))[1, 1]) ≈ reference[name].se rtol = 1.0e-5
                @test fit.se ≈ sqrt(inv(Symmetric(information))[1, 1])
                @test !(fit.se ≈ reference[name].se)
            end
            r = estimate_effect(est, d)
            @test r.effect ≈ 1 - exp(fit.beta)
            @test r.lower ≈ 1 - exp(fit.beta + z * fit.se)
            @test r.upper ≈ 1 - exp(fit.beta - z * fit.se)
        end

        # With the variance held near zero the frailty model is the plain Cox model.
        tiny = typeof(frailty)(:cluster; variance_bounds = (1.0e-10, 2.0e-10))
        @test estimate_effect(CoxHazardRatio(; frailty = tiny), data).effect ≈
            estimate_effect(CoxHazardRatio(), data).effect rtol = 1.0e-6
        @test_throws ArgumentError CoxHazardRatio(; cluster = :cluster, frailty)
        @test_throws ArgumentError typeof(frailty)(:cluster; variance_bounds = (1.0, 0.5))
    end
end
