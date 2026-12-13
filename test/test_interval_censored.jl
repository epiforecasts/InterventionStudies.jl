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
    # never infected, so everyone still at risk then is censored there, and a
    # person whose follow-up ends earlier at their own last test.
    @test s.lower == [3.0, 0.0, 5.0, 10.0, 10.0, 0.0, 10.0, 5.0, 10.0]
    @test s.upper == [3.0, 5.0, 10.0, Inf, Inf, 5.0, Inf, Inf, 10.0]
    @test s.event == [true, true, true, false, false, true, false, false, true]
    @test s.arm == data.arm
    @test_throws ArgumentError serology_data(data, Float64[])
    # A test at enrolment adds nothing: everyone is known uninfected then.
    with_baseline = serology_data(data, [0.0, 10.0, 5.0])
    @test with_baseline.lower == s.lower
    @test with_baseline.upper == s.upper

    # A case whose follow-up ends before the next test is not found by it.
    short = DataFrame(
        arm = ["intervention", "control"], time = [30.0, 25.0], event = [false, true],
        symptomatic = [false, false], until = [30.0, 35.0],
    )
    s = serology_data(short, [20.0, 40.0, 60.0]; follow_up = :until)
    @test s.lower == [20.0, 20.0]
    @test s.upper == [Inf, Inf]
    @test s.event == [false, false]
    # A row without a case leaves the risk set at its time, as the control row
    # of a stepped-wedge trial does at crossover, whatever its follow-up.
    crossed = DataFrame(arm = ["control"], time = [20.0], event = [false], symptomatic = [false], until = [60.0])
    @test serology_data(crossed, 10.0:10.0:60.0; follow_up = :until).lower == [20.0]
    # A symptomatic case after the last test of its row is not seen: rows
    # without a case are censored there too.
    short.symptomatic .= true
    @test serology_data(short, [20.0, 40.0, 60.0]; follow_up = :until).upper == [Inf, Inf]

    # Intervals start no earlier than the entry of their row, when the row is
    # known to be uninfected.
    entered = DataFrame(
        arm = ["intervention", "control", "control"], entry = [20.0, 20.0, 30.0],
        time = [25.0, 50.0, 35.0], event = [true, false, true], symptomatic = [false, false, false],
    )
    s = serology_data(entered, [20.0, 40.0, 60.0]; entry = :entry)
    @test s.lower == [20.0, 40.0, 30.0]
    @test s.upper == [40.0, Inf, 40.0]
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

    # A data set on which the line search over the baseline steps to an
    # interval with no mass: the step is rejected and the fit goes on.
    raw = readdlm(joinpath(reference_dir, "interval_cox_individual_data.csv"), ',', Any; header = true)[1]
    individual = DataFrame(
        arm = string.(raw[:, 1]), lower = Float64.(raw[:, 2]),
        upper = [u isa Real ? Float64(u) : Inf for u in raw[:, 3]],
    )
    individual_coef = only(readdlm(joinpath(reference_dir, "interval_cox_individual_reference.csv"), ',', Float64; header = true)[1])
    @test InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(), individual)[1] ≈ individual_coef atol = 1.0e-4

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
        arm = replace.(string.(raw[:, 1]), "\"" => ""), entry = Float64.(raw[:, 2]),
        lower = Float64.(raw[:, 3]), upper = [u isa Real ? Float64(u) : Inf for u in raw[:, 4]],
    )
    coef, se = vec(readdlm(joinpath(reference_dir, "interval_cox_grouped_reference.csv"), ',', Float64; header = true)[1])
    fit = InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(entry = :entry), data)
    @test fit[1] ≈ coef atol = 1.0e-6
    @test fit[2] ≈ se rtol = 0.01
    # Ignoring the entries charges the late entrants for the first interval.
    @test abs(InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(), data)[1] - coef) > 0.01

    @test_throws ArgumentError estimate_effect(
        IntervalCoxHazardRatio(entry = :entry),
        DataFrame(arm = ["intervention", "control"], entry = [5.0, 0.0], lower = [5.0, 1.0], upper = [5.0, Inf]),
    )
end

# An entry inside an innermost interval of Turnbull lets the baseline drop
# there at no cost to the late entrants, so the entries join the support. The
# reference maximises the likelihood directly over masses at every time.
@testset "interval-censored Cox with entries inside intervals" begin
    reference_dir = joinpath(@__DIR__, "reference")
    raw = readdlm(joinpath(reference_dir, "interval_cox_entry_data.csv"), ',', Any; header = true)[1]
    data = DataFrame(
        arm = replace.(string.(raw[:, 1]), "\"" => ""), entry = Float64.(raw[:, 2]),
        lower = Float64.(raw[:, 3]), upper = [u isa Real ? Float64(u) : Inf for u in raw[:, 4]],
    )
    coef = vec(readdlm(joinpath(reference_dir, "interval_cox_entry_reference.csv"), ',', Float64; header = true)[1])[1]
    @test InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(entry = :entry), data)[1] ≈ coef atol = 1.0e-4

    # People with their own test times and late entries, several inside the
    # innermost intervals.
    raw = readdlm(joinpath(reference_dir, "interval_cox_late_entry_data.csv"), ',', Any; header = true)[1]
    reference = readdlm(joinpath(reference_dir, "interval_cox_late_entry_reference.csv"), ',', Float64; header = true)[1]
    for (k, coef) in zip(reference[:, 1], reference[:, 2])
        rows = raw[:, 1] .== k
        late = DataFrame(
            arm = string.(raw[rows, 2]), entry = Float64.(raw[rows, 3]),
            lower = Float64.(raw[rows, 4]), upper = [u isa Real ? Float64(u) : Inf for u in raw[rows, 5]],
        )
        @test InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(entry = :entry), late)[1] ≈ coef atol = 1.0e-4
    end

    # A small data set with an almost flat profile: the standard error comes
    # from the curvature of the profile, not of the likelihood with the
    # baseline held fixed. It is large, or `NaN` where rounding leaves the
    # curvature of the flat profile without a sign.
    flat = DataFrame(
        arm = ["control", "intervention", "intervention", "intervention", "intervention", "intervention", "control", "control", "intervention", "intervention", "intervention", "control", "intervention", "control", "intervention"],
        entry = [0.0, 1.6, 8.8, 4.5, 1.1, 6.1, 5.1, 11.5, 11.8, 1.8, 11.7, 9.5, 17.7, 7.2, 2.4],
        lower = [8.4, 1.6, 8.8, 4.5, 14.0, 6.1, 5.1, 11.5, 18.7, 10.7, 23.0, 13.7, 17.7, 7.2, 2.4],
        upper = [16.8, 10.4, 12.3, 10.2, 19.5, 10.7, 10.7, 17.5, 22.5, 14.8, 31.1, 19.4, 26.6, 15.2, 10.4],
    )
    @test !(InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(entry = :entry), flat)[2] <= 10)
end

# The profile likelihood has two local maxima, at about 0.62 and 0.864, and the
# slope jumps upwards between them. I found the maximum by evaluating the
# profile over a fine grid of log hazard ratios.
@testset "interval-censored Cox with two local maxima of the profile" begin
    two_maxima = DataFrame(
        arm = ["intervention", "control", "intervention", "intervention", "control", "control", "intervention", "control", "intervention", "intervention", "control", "control", "control", "control"],
        entry = [3.8, 0.0, 0.0, 10.9, 0.0, 8.2, 0.0, 0.0, 5.6, 0.0, 8.6, 0.0, 0.5, 0.0],
        lower = [12.9, 13.2, 1.4, 18.8, 9.0, 21.6, 2.8, 11.7, 18.7, 10.8, 18.8, 10.1, 4.1, 1.6],
        upper = [17.1, 23.2, 7.7, 27.3, 12.8, 29.6, 9.9, 19.7, 28.6, 14.8, 22.4, Inf, 7.0, Inf],
    )
    @test InterventionStudies.log_ratio_se(IntervalCoxHazardRatio(entry = :entry), two_maxima)[1] ≈ 0.864 atol = 2.0e-3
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

    # With rows entering late, the reference is the Cox fit with entry times.
    data.entry = [isodd(i ÷ 2) ? 5.0 : 0.0 for i in eachindex(arm)]
    keep = data.time .> data.entry
    late = data[keep, :]
    cox = estimate_effect(CoxHazardRatio(entry = :entry), late)
    interval = estimate_effect(IntervalCoxHazardRatio(entry = :entry), late)
    @test interval.effect ≈ cox.effect atol = 0.005
    @test interval.upper - interval.lower ≈ cox.upper - cox.lower rtol = 0.02
end

# A stepped-wedge trial with a test at each crossover: each row starts known to
# be uninfected, and the interval-censored model recovers the efficacy from
# serology alone, as the Cox model with entry times does from exact times.
@testset "interval-censored Cox in a stepped-wedge trial" begin
    rng = StableRNG(3)
    n = 4000
    cluster = [mod1(i, 8) for i in 1:n]
    crossover = [10.0 * (1 + mod(c, 4)) for c in cluster]
    t = map(crossover) do s
        e = randexp(rng) / 0.02
        e <= s ? e : s + (e - s) / 0.4
    end
    table = DataFrame(cluster = cluster, intervention_time = crossover, event_time = t, symptomatic = falses(n))
    design = SteppedWedge(steps = 4, first_step = 10.0, step_length = 10.0)
    data = trial_data(table, design; end_of_follow_up = 60.0, columns = (:symptomatic,))
    cox = estimate_effect(CoxHazardRatio(entry = :entry), data)
    s = serology_data(data, 10.0:10.0:60.0; entry = :entry)
    interval = estimate_effect(IntervalCoxHazardRatio(entry = :entry), s)
    @test interval.lower < 0.6 < interval.upper
    @test interval.effect ≈ cox.effect atol = 0.03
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
        outbreak, design, when -> MassVaccination(; eligibility_time = when, protection = 0.6, mode = LeakyMode())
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

# An event in an interval where no row of the other arm is at risk.
@testset "interval-censored Cox with no finite maximum" begin
    rows = [(arm = "intervention", lower = 4.0, upper = 5.0)]
    append!(rows, fill((arm = "intervention", lower = 3.0, upper = Inf), 13))
    append!(rows, fill((arm = "control", lower = 0.0, upper = 1.0), 4))
    append!(rows, fill((arm = "control", lower = 1.0, upper = 2.0), 4))
    append!(rows, fill((arm = "control", lower = 3.0, upper = Inf), 6))
    data = DataFrame(rows)
    for data in (data, transform(data, :arm => ByRow(a -> a == "control" ? "intervention" : "control") => :arm))
        result = estimate_effect(IntervalCoxHazardRatio(), data)
        @test all(isnan, result)
    end
end

# With crossovers between tests, an infection found at the first test after a
# crossover may have happened before it. The rows of a person are analysed as
# one interval with the crossover inside it.
@testset "interval-censored Cox with crossovers between tests" begin
    rng = StableRNG(3)
    n = 8000
    cluster = [mod1(i, 8) for i in 1:n]
    crossover = [10.0 * (1 + mod(c, 4)) for c in cluster]
    t = map(crossover) do s
        e = randexp(rng) / 0.02
        e <= s ? e : s + (e - s) / 0.4
    end
    table = DataFrame(cluster = cluster, intervention_time = crossover, event_time = t, symptomatic = falses(n))
    design = SteppedWedge(steps = 4, first_step = 10.0, step_length = 10.0)
    data = trial_data(table, design; end_of_follow_up = 60.0, columns = (:symptomatic,))
    tests = [20.0, 40.0, 60.0]
    rows = serology_data(data, tests; entry = :entry)
    merged = serology_data(data, tests; entry = :entry, crossover = :crossover, person = :person)
    @test nrow(merged) == n
    separate = estimate_effect(IntervalCoxHazardRatio(entry = :entry), rows)
    fit = estimate_effect(IntervalCoxHazardRatio(entry = :entry, crossover = :crossover), merged)
    @test separate.lower > 0.6
    @test fit.lower < 0.6 < fit.upper
    @test fit.effect ≈ 0.6 atol = 0.05

    # Tests at the crossovers give the same data as before.
    at_crossovers = serology_data(data, 10.0:10.0:60.0; entry = :entry)
    merged = serology_data(data, 10.0:10.0:60.0; entry = :entry, crossover = :crossover, person = :person)
    @test estimate_effect(IntervalCoxHazardRatio(entry = :entry, crossover = :crossover), merged).effect ≈
        estimate_effect(IntervalCoxHazardRatio(entry = :entry), at_crossovers).effect atol = 1.0e-3

    @test_throws ArgumentError serology_data(data, tests; entry = :entry, crossover = :crossover)
end
