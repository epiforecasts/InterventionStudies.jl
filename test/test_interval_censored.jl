using DataFrames
using Distributions
using EpiBranch
using DelimitedFiles
using Random: randexp
using StableRNGs
using Statistics

@testset "serology_data" begin
    data = DataFrame(
        arm = ["intervention", "control", "control", "intervention", "control", "control", "intervention", "control", "control"],
        time = [3.0, 3.0, 7.0, 12.0, 12.0, 4.0, 11.0, 8.0, 10.0],
        event = [true, true, true, true, false, true, true, false, true],
        symptomatic = [true, false, false, false, false, missing, true, false, true],
    )
    s = serology_data(data, [10.0, 5.0])
    # A symptomatic case is seen when it happens and the others are found at
    # the next test. After the last test a case cannot be told from a person
    # never infected, so everyone still at risk then is censored there.
    @test s.lower == [3.0, 0.0, 5.0, 10.0, 10.0, 0.0, 10.0, 8.0, 10.0]
    @test s.upper == [3.0, 5.0, 10.0, Inf, Inf, 5.0, Inf, Inf, 10.0]
    @test s.event == [true, true, true, false, false, true, false, false, true]
    @test s.arm == data.arm
    @test_throws ArgumentError serology_data(data, Float64[])
    @test_throws ArgumentError serology_data(data, [0.0, 5.0])
end

@testset "interval-censored Cox against icenReg" begin
    reference_dir = joinpath(@__DIR__, "reference")
    raw = readdlm(joinpath(reference_dir, "interval_cox_data.csv"), ',', Any; header = true)[1]
    data = DataFrame(
        arm = replace.(string.(raw[:, 1]), "\"" => ""), lower = Float64.(raw[:, 2]),
        upper = [u isa Real ? Float64(u) : Inf for u in raw[:, 3]],
    )
    coef = only(readdlm(joinpath(reference_dir, "interval_cox_reference.csv"), ',', Float64; header = true)[1])
    r = estimate_effect(IntervalCoxHazardRatio(), data)
    @test log(1 - r.effect) ≈ coef atol = 1.0e-4
    @test r.lower < r.effect < r.upper

    # A stratum shared by every row changes nothing.
    data.stratum .= 1
    @test estimate_effect(IntervalCoxHazardRatio(strata = :stratum), data).effect ≈ r.effect atol = 1.0e-8

    no_cases = DataFrame(arm = ["intervention", "control"], lower = [1.0, 0.0], upper = [Inf, 2.0])
    @test all(isnan, estimate_effect(IntervalCoxHazardRatio(), no_cases))
    @test_throws ArgumentError estimate_effect(
        IntervalCoxHazardRatio(), DataFrame(arm = ["control"], lower = [2.0], upper = [1.0])
    )
end

# With common test times, as `serology_data` gives them, intervals share their
# endpoints and the model is a binomial GLM with a complementary log-log link.
@testset "interval-censored Cox against a grouped-time GLM" begin
    reference_dir = joinpath(@__DIR__, "reference")
    raw = readdlm(joinpath(reference_dir, "interval_cox_grouped_data.csv"), ',', Any; header = true)[1]
    data = DataFrame(
        arm = replace.(string.(raw[:, 1]), "\"" => ""), lower = Float64.(raw[:, 2]),
        upper = [u isa Real ? Float64(u) : Inf for u in raw[:, 3]],
    )
    coef, se = vec(readdlm(joinpath(reference_dir, "interval_cox_grouped_reference.csv"), ',', Float64; header = true)[1])
    fit = InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(), data)
    @test fit[1] ≈ coef atol = 1.0e-6
    @test fit[2] ≈ se rtol = 0.01
end

@testset "interval-censored Cox with exact times" begin
    rng = StableRNG(7)
    arm = [isodd(i) ? "intervention" : "control" for i in 1:2000]
    t = [rand(rng) < 0.5 ? randexp(rng) * 40 : randexp(rng) * 100 for _ in arm] ./ ifelse.(arm .== "intervention", 0.4, 1.0)
    data = DataFrame(arm = arm, time = min.(t, 30.0), event = t .<= 30.0)
    data.lower = data.time
    data.upper = ifelse.(data.event, data.time, Inf)
    cox = estimate_effect(CoxHazardRatio(), data)
    interval = estimate_effect(IntervalCoxHazardRatio(), data)
    @test interval.effect ≈ cox.effect atol = 0.005
    @test interval.upper - interval.lower ≈ cox.upper - cox.lower rtol = 0.02
end

# icenReg does not stratify, so the reference is the stratified Cox fit to the
# same exact times. The stratum with the higher baseline hazard has more people
# in the intervention arm, so a fit that ignores the strata is biased.
@testset "interval-censored Cox with two strata" begin
    rng = StableRNG(3)
    n = 2000
    stratum = [i <= n ÷ 2 ? "low" : "high" for i in 1:n]
    arm = [rand(rng) < (s == "high" ? 0.75 : 0.25) ? "intervention" : "control" for s in stratum]
    hazard = ifelse.(stratum .== "high", 0.1, 0.01) .* ifelse.(arm .== "intervention", 0.4, 1.0)
    t = randexp(rng, n) ./ hazard
    data = DataFrame(arm = arm, stratum = stratum, time = min.(t, 30.0), event = t .<= 30.0)
    data.lower = data.time
    data.upper = ifelse.(data.event, data.time, Inf)
    cox = estimate_effect(CoxHazardRatio(strata = :stratum), data)
    interval = estimate_effect(IntervalCoxHazardRatio(strata = :stratum), data)
    @test interval.effect ≈ cox.effect atol = 0.005
    @test interval.upper - interval.lower ≈ cox.upper - cox.lower rtol = 0.02
    @test abs(estimate_effect(IntervalCoxHazardRatio(), data).effect - cox.effect) > 0.05

    # Pooled across the strata, each stratum weighs by its inverse variance.
    fits = [InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(), data[data.stratum .== s, :]) for s in ("low", "high")]
    weights = [1 / se^2 for (_, se) in fits]
    log_ratio = sum(w * b for (w, (b, _)) in zip(weights, fits)) / sum(weights)
    pooled = estimate_effect(InverseVarianceMeta(IntervalCoxHazardRatio(); strata = :stratum), data)
    @test pooled.effect ≈ 1 - exp(log_ratio)
    @test pooled.upper - pooled.lower > 0
    @test pooled.effect ≈ cox.effect atol = 0.05
end

# A leaky vaccine in an EpiBranch outbreak: the interval-censored model
# recovers its efficacy from symptomatic cases and three serological tests, as
# Kahn et al. (2019) found.
@testset "interval-censored Cox in simulated trials" begin
    design = IndividuallyRandomised()
    outbreak = ModelSpec(
        HomogeneousProcess(; transmission_rate = 1.5, population_size = 3000);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
            Transition(:symptomatic; from = :infection, delay = 0.0, probability = 0.2),
        ]
    )
    model = add_design(
        outbreak, design, when -> MassVaccination(; eligibility_time = when, efficacy = 0.6, mode = LeakyMode())
    )
    run = rng -> begin
        state = simulate(model; n_initial = 10, rng)
        table = person_table(state, design; columns = (:symptomatic,))
        data = trial_data(table, design; end_of_follow_up = 150.0, exclude = :index, columns = (:symptomatic,))
        count(data.event) < 100 && return nothing
        estimate_effect(IntervalCoxHazardRatio(), serology_data(data, [50.0, 100.0, 150.0]))
    end
    oc = operating_characteristics(run, 40; truth = 0.6, rng = StableRNG(11))
    @test oc.n_analysed >= 30
    @test abs(oc.bias) < 0.03
    @test oc.coverage >= 0.85
end
