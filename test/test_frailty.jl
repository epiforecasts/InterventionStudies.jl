using DataFrames
using DelimitedFiles
using InterventionStudies: Tables

@testset "Cox with a log-normal frailty against R's coxme" begin
    reference_dir = joinpath(@__DIR__, "reference")
    function read_data(file, columns)
        raw = readdlm(joinpath(reference_dir, file), ',', Any; header = true)[1]
        table = DataFrame(raw, columns)
        table.arm = replace.(string.(table.arm), "\"" => "")
        table.event = table.event .== 1
        return table
    end
    data = read_data("cox_data.csv", [:arm, :time, :event, :stratum, :cluster])
    entry = read_data("cox_entry_data.csv", [:entry, :time, :event, :arm, :cluster, :stratum])
    ref = readdlm(joinpath(reference_dir, "cox_frailty_reference.csv"), ',', Any; header = true)[1]
    reference = Dict(
        replace(string(r[1]), "\"" => "") =>
            (coef = Float64(r[2]), se = Float64(r[3]), variance = Float64(r[4]), loglik = Float64(r[5]))
            for r in eachrow(ref)
    )
    frailty = LogNormalFrailty(:cluster)
    z = 1.959963984540054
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
        fit = InterventionStudies.fit_frailty(
            frailty, strata, x, start, Float64.(columns.time), columns.event, columns.cluster
        )
        # Near its maximum the integrated likelihood changes little with the
        # variance. The variances therefore agree less closely than the likelihoods.
        @test fit.beta ≈ reference[name].coef atol = 1.0e-4
        @test fit.se ≈ reference[name].se rtol = 1.0e-3
        @test fit.variance ≈ reference[name].variance rtol = 1.0e-3
        @test fit.loglik ≈ reference[name].loglik atol = 1.0e-5
        r = estimate_effect(est, d)
        @test r.effect ≈ 1 - exp(fit.beta)
        @test r.lower ≈ 1 - exp(fit.beta + z * fit.se)
        @test r.upper ≈ 1 - exp(fit.beta - z * fit.se)
    end

    # With the variance held near zero the frailty model is the plain Cox model.
    tiny = LogNormalFrailty(:cluster; variance_bounds = (1.0e-10, 2.0e-10))
    @test estimate_effect(CoxHazardRatio(; frailty = tiny), data).effect ≈
        estimate_effect(CoxHazardRatio(), data).effect rtol = 1.0e-6
    @test_throws ArgumentError CoxHazardRatio(; cluster = :cluster, frailty)
    @test_throws ArgumentError LogNormalFrailty(:cluster; variance_bounds = (1.0, 0.5))
end
