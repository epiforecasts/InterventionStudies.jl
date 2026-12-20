using DataFrames
using DelimitedFiles
using Distributions
using Random: randexp, randperm
using StableRNGs
using Statistics

@testset "TestNegativeOddsRatio by hand" begin
    data = DataFrame(
        vaccinated = vcat(fill(true, 30), fill(false, 70)),
        test_positive = vcat(fill(true, 10), fill(false, 20), fill(true, 40), fill(false, 30)),
    )
    r = estimate_effect(TestNegativeOddsRatio(), data)
    @test r.effect ≈ 1 - (10 * 30) / (20 * 40)
    se = sqrt(1 / 10 + 1 / 20 + 1 / 40 + 1 / 30)
    @test r.lower ≈ 1 - (10 * 30) / (20 * 40) * exp(1.959963984540054 * se)
end

struct VaccineReducedIllness <: AbstractOtherIllness
    rate::Float64
    relative_rate::Float64
end

function InterventionStudies.other_illness_times(
        illness::VaccineReducedIllness, rng, person, vaccinated, start, stop
    )
    rate = illness.rate * (vaccinated ? illness.relative_rate : 1.0)
    return start .+ (stop - start) .* sort!(rand(rng, rand(rng, Poisson(rate * (stop - start)))))
end

@testset "illness from other causes" begin
    @test_throws ArgumentError RecurrentIllness(-0.1)
    @test_throws ArgumentError ImmunisingIllness([0.1, Inf])
    rng = StableRNG(7)
    illnesses(illness, start, stop) =
        [InterventionStudies.other_illness_count(illness, rng, nothing, false, start, stop) for _ in 1:100_000]

    @test mean(illnesses(RecurrentIllness(0.02), 10.0, 60.0)) ≈ 1.0 atol = 0.01
    # The hazard of each day: illness only on days 2 and 4 to 5.
    daily = [0.0, 0.0, 0.3, 0.0, 0.5]
    @test mean(illnesses(RecurrentIllness(daily), 0.0, 10.0)) ≈ 0.8 atol = 0.01
    @test mean(illnesses(RecurrentIllness(daily), 2.5, 4.5)) ≈ 0.15 + 0.25 atol = 0.01
    @test all(==(0), illnesses(RecurrentIllness(daily), 0.0, 2.0))

    immunising = illnesses(ImmunisingIllness(0.02), 10.0, 60.0)
    @test maximum(immunising) == 1
    @test mean(immunising) ≈ exp(-0.2) - exp(-1.2) atol = 0.005
    @test mean(illnesses(ImmunisingIllness(daily), 3.0, 10.0)) ≈ exp(-0.3) - exp(-0.8) atol = 0.005

    # Each illness is tested with the care-seeking probability.
    table = DataFrame(vaccinated = rand(rng, 100_000) .< 0.5, event_time = fill(NaN, 100_000))
    data = test_negative_data(
        rng, table; stop = 50.0, other_illness = RecurrentIllness(0.02),
        care_seeking = v -> v ? 0.8 : 0.4
    )
    @test !any(data.test_positive)
    @test count(data.vaccinated) / count(table.vaccinated) ≈ 0.8 atol = 0.02
    @test count(.!data.vaccinated) / count(.!table.vaccinated) ≈ 0.4 atol = 0.02

    # Illness defined outside the package that is less common in vaccinated
    # people, with vaccination in a column of another name.
    other = DataFrame(vax = table.vaccinated, event_time = table.event_time)
    data = test_negative_data(
        rng, other; vaccinated = :vax, stop = 50.0,
        other_illness = VaccineReducedIllness(0.02, 0.5)
    )
    @test count(data.vaccinated) / count(other.vax) ≈ 0.5 atol = 0.02
    @test count(.!data.vaccinated) / count(.!other.vax) ≈ 1.0 atol = 0.02
end

@testset "test time and further columns" begin
    rng = StableRNG(3)
    n = 20_000
    table = DataFrame(
        vaccinated = rand(rng, n) .< 0.5, event_time = fill(NaN, n),
        cluster = rand(rng, 1:5, n), contact = rand(rng, n) .< 0.3
    )
    table.event_time[1:100] .= 25.0
    data = test_negative_data(
        rng, table; start = 10.0, stop = 50.0, other_illness = 0.01,
        columns = (:cluster,),
        care_seeking = (v, positive, row) -> row.contact ? 0.9 : 0.1
    )
    @test names(data) == ["person", "time", "vaccinated", "test_positive", "cluster"]
    @test all(10.0 .<= data.time .<= 50.0)
    @test all(==(25.0), data.time[data.test_positive])
    @test data.cluster == table.cluster[data.person]
    @test data.vaccinated == table.vaccinated[data.person]
    @test count(table.contact[data.person][.!data.test_positive]) /
        count(.!data.test_positive) ≈ 0.3 * 0.9 / (0.3 * 0.9 + 0.7 * 0.1) atol = 0.02
    # The times follow the hazard of each day: no illness after day 2.
    daily = test_negative_data(
        rng, table; stop = 10.0, other_illness = RecurrentIllness([0.0, 0.2])
    )
    @test all(1.0 .<= daily.time[.!daily.test_positive] .<= 2.0)
    # Kept names may not replace a column of the result or be missing from the table.
    clash = hcat(table, DataFrame(time = zeros(n)))
    @test_throws ArgumentError test_negative_data(
        rng, clash; stop = 10.0, other_illness = 0.01, columns = (:time,)
    )
    @test_throws ArgumentError test_negative_data(
        rng, table; stop = 10.0, other_illness = 0.01, columns = (:missing_column,)
    )
end

# Lewnard, Tedijanto, Cowling and Lipsitch (2018) give the test-negative
# estimate when a share φ of the vaccinated respond, with hazard ratio θ, under
# an infection hazard of cumulative value H: from cumulative cases (their
# Eq 1a) and from the rates at which cases are ascertained at the end of
# follow-up (Eq 1b). Neither depends on illness from other causes, as long as
# it does not depend on vaccination.
lewnard_cumulative(φ, θ, H) = φ * (1 - (1 - exp(-θ * H)) / (1 - exp(-H)))
lewnard_rate(φ, θ, H) = φ * (1 - θ * exp(-H * (θ - 1)))

# A population of `n` people infected from outside at constant hazard `λ` from
# time 0, half of them vaccinated at time 0. A share `φ` of the vaccinated
# respond, and their hazard is multiplied by `θ`.
function lewnard_table(rng, n, λ, φ, θ)
    vaccinated = rand(rng, n) .< 0.5
    ratio = [v && rand(rng) < φ ? θ : 1.0 for v in vaccinated]
    return DataFrame(vaccinated = vaccinated, event_time = randexp(rng, n) ./ (λ .* ratio))
end

# After 90 days at λ = 0.001, 0.005 and 0.01 a day, the paper reports estimates
# 2.2%, 11.2% and 22.1% below an efficacy of 50% for a leaky vaccine, and 2.0%,
# 10.0% and 20.0% below for a leaky-or-nothing vaccine with φ = 0.9.
@testset "test-negative bias, Lewnard et al. (2018)" begin
    rng = StableRNG(21)
    t, n = 90, 400_000
    scenarios = ((1.0, 0.5, (0.022, 0.112, 0.221)), (0.9, 4 / 9, (0.02, 0.1, 0.2)))
    for (φ, θ, reported) in scenarios, (λ, bias) in zip((0.001, 0.005, 0.01), reported)
        expected = lewnard_cumulative(φ, θ, λ * t)
        @test (0.5 - expected) / 0.5 ≈ bias atol = 5.0e-4
        table = lewnard_table(rng, n, λ, φ, θ)
        data = test_negative_data(rng, table; stop = t, other_illness = 0.005, care_seeking = 0.6)
        @test estimate_effect(TestNegativeOddsRatio(), data).effect ≈ expected atol = 0.02
    end

    # Care-seeking that differs with vaccination but not with the cause of
    # illness cancels in the odds ratio.
    table = lewnard_table(rng, n, 0.005, 1.0, 0.5)
    data = test_negative_data(
        rng, table; stop = t, other_illness = 0.005, care_seeking = v -> v ? 0.8 : 0.4
    )
    @test estimate_effect(TestNegativeOddsRatio(), data).effect ≈ lewnard_cumulative(1, 0.5, 0.45) atol = 0.03

    # Their Web Appendix 1: illness from other causes that immunises, here
    # with a seasonal hazard, leaves the estimate unchanged.
    table = lewnard_table(rng, n, 0.01, 0.9, 4 / 9)
    seasonal = [0.02 * exp(-((d - 45) / 20)^2) for d in 0:(t - 1)]
    data = test_negative_data(rng, table; stop = t, other_illness = ImmunisingIllness(seasonal))
    @test estimate_effect(TestNegativeOddsRatio(), data).effect ≈ lewnard_cumulative(0.9, 4 / 9, 0.9) atol = 0.02

    # Their Web Appendix 2: the estimate from the rates of ascertainment turns
    # negative once λt exceeds ln(θ) / (θ - 1), here after 139 days, while the
    # estimate from cumulative cases stays positive.
    table = lewnard_table(rng, n, 0.01, 1.0, 0.5)
    for day in (100, 180)
        @test sign(lewnard_rate(1, 0.5, 0.01 * day)) == (day < log(0.5) / (0.5 - 1) / 0.01 ? 1 : -1)
        window = test_negative_data(
            rng, table; start = day - 5, stop = day + 5, other_illness = 0.005
        )
        @test estimate_effect(TestNegativeOddsRatio(), window).effect ≈ lewnard_rate(1, 0.5, 0.01 * day) atol = 0.08
    end
    cumulative = test_negative_data(rng, table; stop = 180, other_illness = 0.005)
    @test estimate_effect(TestNegativeOddsRatio(), cumulative).effect ≈ lewnard_cumulative(1, 0.5, 1.8) atol = 0.02
end

@testset "care-seeking that depends on the cause of illness" begin
    rng = StableRNG(22)
    theta, lambda, t, n = 0.5, 0.005, 90.0, 400_000
    vaccinated = rand(rng, n) .< 0.5
    infection = rand.(rng, Exponential.(1 ./ (lambda .* ifelse.(vaccinated, theta, 1.0))))
    table = DataFrame(vaccinated = vaccinated, event_time = ifelse.(infection .<= t, infection, NaN))
    seeks(v, positive) = positive ? (v ? 0.9 : 0.45) : 0.3
    data = test_negative_data(
        rng, table; stop = t, other_illness = 0.005, care_seeking = seeks
    )
    odds_ratio = (1 - exp(-theta * lambda * t)) / (1 - exp(-lambda * t))
    expected = 1 - 2 * odds_ratio
    @test estimate_effect(TestNegativeOddsRatio(), data).effect ≈ expected atol = 0.03
    @test count(data.test_positive) < nrow(data)
end

@testset "sample_participants" begin
    rng = StableRNG(1)
    data = DataFrame(id = 1:100, test_positive = vcat(fill(true, 30), fill(false, 70)))
    s = sample_participants(rng, data; n_positive = 10, n_negative = 20)
    @test count(s.test_positive) == 10
    @test count(.!s.test_positive) == 20
    @test allunique(s.id)
    @test issorted(s.id)
    all_rows = sample_participants(rng, data; n_positive = 50, n_negative = 0)
    @test nrow(all_rows) == 30
    @test_throws ArgumentError sample_participants(rng, data; n_positive = -1, n_negative = 0)
end

@testset "one_test_per_person" begin
    data = DataFrame(
        person = [1, 1, 1, 2, 2, 3, 4, 4],
        time = [8.0, 2.0, 5.0, 1.0, 3.0, 4.0, 6.0, 1.0],
        test_positive = [true, false, true, false, false, true, false, true],
    )
    kept = one_test_per_person(StableRNG(14), data)
    # Person 1 keeps the positive test at 5, person 3 their only test and
    # person 4 the positive test at 1, after which their negative one is dropped.
    @test kept.person == [1, 2, 3, 4]
    @test kept.time[[1, 3, 4]] == [5.0, 4.0, 1.0]
    @test kept.test_positive == [true, false, true, true]
    renamed = rename(data, :person => :id, :time => :t, :test_positive => :pos)
    @test one_test_per_person(StableRNG(1), renamed; person = :id, time = :t, test_positive = :pos).pos ==
        [true, false, true, true]

    # People with three negative tests each keep each test a third of the
    # time, drawn for each person apart.
    three = DataFrame(person = repeat(1:6000; inner = 3), time = repeat([1.0, 2.0, 3.0], 6000), test_positive = false)
    times = one_test_per_person(StableRNG(17), three).time
    @test [mean(times .== t) for t in 1:3] ≈ fill(1 / 3, 3) atol = 0.025

    # Against a person-by-person search: the earliest positive test where
    # there is one, and otherwise a negative test of the same person.
    rng = StableRNG(15)
    n = 3000
    many = DataFrame(
        person = rand(rng, 1:800, n), time = round.(30 .* rand(rng, n); digits = 3),
        test_positive = rand(rng, n) .< 0.2
    )
    kept = one_test_per_person(rng, many)
    @test sort(kept.person) == sort(unique(many.person))
    for row in eachrow(kept)
        own = many[many.person .== row.person, :]
        if any(own.test_positive)
            @test row.test_positive && row.time == minimum(own.time[own.test_positive])
        else
            @test !row.test_positive && row.time in own.time
        end
    end

    # The test kept of a person does not depend on the order of the rows or
    # on the tests of other people.
    kept_time(d) = Dict(zip(d.person, d.time))
    base = kept_time(one_test_per_person(StableRNG(16), many))
    shuffled = kept_time(one_test_per_person(StableRNG(16), many[randperm(rng, n), :]))
    fewer = kept_time(one_test_per_person(StableRNG(16), many[many.person .> 400, :]))
    @test shuffled == base
    @test all(fewer[p] == base[p] for p in keys(fewer))

    # Two tests of one person at the same time are told apart by their other
    # columns, so the kept test does not depend on which row comes first.
    for positive in (false, true)
        tied = DataFrame(person = [1, 1], time = [2.0, 2.0], test_positive = positive, tag = ["a", "b"])
        @test one_test_per_person(StableRNG(1), tied) == one_test_per_person(StableRNG(1), tied[[2, 1], :])
    end

    # Columns that `isless` cannot order still break ties, whatever the order
    # of the rows, including a column mixing values of different types.
    extras = (
        [nothing, nothing], [1 + 2im, 1 - 2im], [Dict(:a => 1), Dict(:a => 2)],
        Any[1, "a"], Any[2.5, "a", 1, :b, nothing, 'c', 1 // 2],
    )
    for extra in extras, positive in (false, true)
        tied = DataFrame(person = 1, time = 2.0, test_positive = positive, extra = extra)
        orders = [[reverse(eachindex(extra))]; [randperm(rng, length(extra)) for _ in 1:30]]
        kept(order) = one_test_per_person(StableRNG(1), tied[order, :])
        @test all(isequal(kept(eachindex(extra)), kept(order)) for order in orders)
    end

    unknown = allowmissing(data, :person)
    unknown.person[2] = missing
    @test_throws "`person`" one_test_per_person(StableRNG(1), unknown)
end

@testset "match_test_negatives" begin
    rng = StableRNG(2)
    data = DataFrame(
        test_positive = [true, true, true, false, false, false, false, false],
        age = ["a", "a", "b", "a", "a", "a", "b", "c"],
    )
    m = match_test_negatives(rng, data; stratum = :age, ratio = 2)
    # The case of stratum "b" has one test-negative, the two cases of "a" have three
    # to share, and "c" has no case.
    for g in groupby(m, :matched_set)
        @test count(g.test_positive) == 1
        @test g.test_positive[1]
        @test length(unique(g.age)) == 1
    end
    @test nrow(m) == 7
    @test length(unique(m.matched_set)) == 3

    # Cases without a test-negative of their stratum are dropped.
    lone = DataFrame(test_positive = [true, false], age = ["a", "b"])
    @test nrow(match_test_negatives(rng, lone; stratum = :age)) == 0

    # Each test-negative is used once.
    many = DataFrame(test_positive = vcat(fill(true, 5), fill(false, 3)), s = 1)
    m = match_test_negatives(rng, many; stratum = :s)
    @test count(m.test_positive) == 3
    @test count(.!m.test_positive) == 3

    @test_throws ArgumentError match_test_negatives(rng, many; stratum = :s, ratio = 0)
    @test_throws ArgumentError match_test_negatives(rng, many; stratum = :s, person = :s)
end

@testset "match_test_negatives never pairs a negative with a later positive of the person" begin
    rng = StableRNG(3)
    # Person 1 tests negative at time 1 and positive at time 2; person 2
    # tests negative at time 3.
    data = DataFrame(
        test_positive = [true, false, false], person = [1, 1, 2],
        time = [2.0, 1.0, 3.0], s = 1,
    )
    for _ in 1:20
        m = match_test_negatives(rng, data; stratum = :s, person = :person, time = :time)
        @test m.person == [1, 2]
    end
    # An earlier positive test can be paired with a later negative one.
    data.time = [1.0, 2.0, 3.0]
    seen = Set{Int}()
    for _ in 1:50
        m = match_test_negatives(rng, data; stratum = :s, person = :person, time = :time)
        push!(seen, m.person[2])
    end
    @test seen == Set([1, 2])
    # With only the person's own earlier negative available, no match remains.
    only = data[1:2, :]
    only.time = [2.0, 1.0]
    @test nrow(match_test_negatives(rng, only; stratum = :s, person = :person, time = :time)) == 0
end

@testset "MantelHaenszelOddsRatio against mantelhaen.test" begin
    reference_dir = joinpath(@__DIR__, "reference")
    counts = readdlm(joinpath(reference_dir, "mantel_haenszel_data.csv"), ',', Any; header = true)[1]
    ref = readdlm(joinpath(reference_dir, "mantel_haenszel_reference.csv"), ',', Any; header = true)[1]
    rows = DataFrame(stratum = Int[], vaccinated = Bool[], test_positive = Bool[])
    for (s, a, b, c, d) in eachrow(counts)
        for (v, p, k) in ((true, true, a), (true, false, b), (false, true, c), (false, false, d))
            append!(rows, DataFrame(stratum = fill(Int(s), Int(k)), vaccinated = v, test_positive = p))
        end
    end
    est = MantelHaenszelOddsRatio(strata = :stratum)
    r = estimate_effect(est, rows)
    @test r.effect ≈ 1 - ref[1] rtol = 1.0e-8
    @test r.lower ≈ 1 - ref[3] rtol = 1.0e-8
    @test r.upper ≈ 1 - ref[2] rtol = 1.0e-8

    one = estimate_effect(MantelHaenszelOddsRatio(), rows[rows.stratum .== 1, :])
    @test one.effect ≈ 1 - (12 * 90) / (60 * 40)
    @test all(isnan, values(estimate_effect(MantelHaenszelOddsRatio(), rows[.!rows.vaccinated, :])))

    none = DataFrame(vaccinated = [true, true, false, false], test_positive = [false, false, true, false])
    for (data, effect) in ((none, 1.0), (DataFrame(vaccinated = none.vaccinated, test_positive = [true, false, false, false]), -Inf))
        mh = estimate_effect(MantelHaenszelOddsRatio(), data)
        tn = estimate_effect(TestNegativeOddsRatio(), data)
        @test mh.effect == effect
        @test isequal(mh, tn)
    end
end

@testset "each person draws from a stream of their own" begin
    n = 200
    table = DataFrame(
        id = 1:n, vaccinated = isodd.(1:n),
        event_time = [i % 4 == 0 ? 10.0 : NaN for i in 1:n]
    )
    tests(d, i) = sort(d.time[d.person .== i])
    draw(table; kwargs...) = test_negative_data(
        StableRNG(3), table; stop = 30.0, other_illness = 0.05, kwargs...
    )
    base = draw(table)

    # An infection prevented in one person leaves everyone else as they were.
    prevented = copy(table)
    prevented.event_time[4] = NaN
    other = draw(prevented)
    @test all(tests(other, i) == tests(base, i) for i in 1:n if i != 4)
    @test tests(other, 4) != tests(base, 4)

    # A person added at the start of the table is keyed by their id.
    added = vcat(DataFrame(id = 0, vaccinated = true, event_time = 3.0), table)
    longer = draw(added)
    @test all(tests(longer, i + 1) == tests(base, i) for i in 1:n)

    # A care-seeking scenario tests a share of the same illnesses.
    halved = draw(table; care_seeking = 0.5)
    @test 0 < nrow(halved) < nrow(base)
    @test all(issubset(tests(halved, i), tests(base, i)) for i in 1:n)

    # Without an id column people are keyed by their row.
    rows = draw(select(table, Not(:id)))
    @test rows == base

    # Ids shared between people, or missing, would give them the same draws.
    duplicated = copy(table)
    duplicated.id[2] = 1
    @test_throws "`id`" draw(duplicated)
    unknown = allowmissing(table, :id)
    unknown.id[2] = missing
    @test_throws "`id`" draw(unknown)

    # An excluded row never keys a stream, so its id may be missing or repeated.
    excluded = allowmissing(table, :id)
    excluded.dropped = (1:n) .== 2
    kept = draw(excluded; exclude = :dropped)
    excluded.id[2] = missing
    @test draw(excluded; exclude = :dropped) == kept
    excluded.id[2] = 1
    @test draw(excluded; exclude = :dropped) == kept
end

@testset "cohort_data" begin
    table = DataFrame(
        vaccinated = [true, true, true, false, false, false],
        index = [false, false, false, false, false, true],
        community = 1:6,
    )
    tests = DataFrame(
        person = [1, 1, 2, 4, 4, 4, 4, 5, 6],
        time = [3.0, 8.0, 4.0, 12.0, 9.0, 6.0, 8.0, 1.0, 2.0],
        test_positive = [false, true, false, true, true, true, true, true, true],
    )
    data = cohort_data(table, tests; start = 2.0, stop = 10.0, exclude = :index, columns = (:community,))
    # Person 1 is a case at their positive test, person 4 at the earliest of
    # three inside follow-up, listed neither first nor last,
    # person 5 tested positive before follow-up and person 6 is excluded.
    @test data.community == [1, 2, 3, 4]
    @test data.arm == ["intervention", "intervention", "intervention", "control"]
    @test data.event == [true, false, false, true]
    @test data.time == [6.0, 8.0, 8.0, 4.0]
    # A positive test after `stop` is not counted.
    @test !any(cohort_data(table, tests; stop = 5.0, exclude = :index).event[[1, 4]])
    @test_throws ArgumentError cohort_data(table, tests; stop = 0.0)
    @test_throws ArgumentError cohort_data(table, tests; stop = 10.0, columns = (:arm,))

    # The cohort estimate counts each person with a positive test once, over
    # the whole population.
    rng = StableRNG(11)
    n = 4000
    population = DataFrame(vaccinated = (1:n) .<= n ÷ 2)
    population.event_time = [rand(rng) < (v ? 0.1 : 0.2) ? 30 * rand(rng) : NaN for v in population.vaccinated]
    tested = test_negative_data(rng, population; stop = 30.0, other_illness = 0.01, care_seeking = 0.5)
    positive = unique(tested.person[tested.test_positive])
    cases_vaccinated = count(population.vaccinated[positive])
    by_hand = ArmCounts(
        cases_vaccinated, count(population.vaccinated),
        length(positive) - cases_vaccinated, count(.!population.vaccinated)
    )
    cohort = cohort_data(population, tested; stop = 30.0)
    @test nrow(cohort) == n
    @test estimate_effect(AttackRateRatio(), cohort) == estimate_effect(AttackRateRatio(), by_hand)
    @test estimate_effect(AttackRateRatio(), cohort).effect ≈ 0.5 atol = 0.1
end

@testset "one_test_per_person" begin
    # Person 1: negative then positive; 2: two positives; 3: three negatives.
    data = DataFrame(
        person = [1, 1, 2, 2, 3, 3, 3], time = [1.0, 2.0, 5.0, 3.0, 1.0, 2.0, 3.0],
        test_positive = [false, true, true, true, false, false, false],
        row = 1:7,
    )
    k = one_test_per_person(StableRNG(1), data)
    @test sort(unique(k.person)) == [1, 2, 3]
    @test nrow(k) == 3
    @test k.row[k.person .== 1] == [2]
    @test k.row[k.person .== 2] == [4]
    @test issorted(k.row)

    chosen = Set{Int}()
    for seed in 1:30
        a = one_test_per_person(StableRNG(seed), data)
        shuffled = data[[7, 3, 5, 1, 6, 2, 4], :]
        b = one_test_per_person(StableRNG(seed), shuffled)
        others = data[data.person .!= 1, :]
        c = one_test_per_person(StableRNG(seed), others)
        @test only(a.row[a.person .== 3]) == only(b.row[b.person .== 3]) ==
            only(c.row[c.person .== 3])
        push!(chosen, only(a.row[a.person .== 3]))
    end
    @test chosen == Set([5, 6, 7])
end
