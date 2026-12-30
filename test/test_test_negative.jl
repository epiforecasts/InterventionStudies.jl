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

# Illness from other causes, written outside the package, that never ends.
struct EndlessIllness <: AbstractOtherIllness end

InterventionStudies.other_illness_episodes(::EndlessIllness, rng, person, vaccinated, start, stop) =
    [(1.0, Inf)]

@testset "illness from other causes" begin
    @test_throws ArgumentError RecurrentIllness(-0.1)
    @test_throws ArgumentError ImmunisingIllness([0.1, Inf])
    rng = StableRNG(7)
    illnesses(illness, start, stop) =
        [length(InterventionStudies.other_illness_times(illness, rng, nothing, false, start, stop)) for _ in 1:100_000]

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
    # Illness that lasts recurs without end, so needs follow-up that ends.
    one = DataFrame(vaccinated = [false], event_time = [1.0], recovery_time = [5.0])
    for testing in (TestAtOnset(), DailyTesting())
        @test_throws r"EpisodicIllness.*finite `stop`" test_negative_data(
            rng, one; stop = Inf, other_illness = EpisodicIllness(0.1, 3.0), testing
        )
    end
    # So does daily testing of an illness that never ends.
    @test_throws r"DailyTesting.*finite `stop`" test_negative_data(
        rng, one; stop = Inf, other_illness = EndlessIllness(), testing = DailyTesting()
    )
    @test test_negative_data(rng, one; stop = 3.5, other_illness = EndlessIllness(), testing = DailyTesting()).time == [1.0, 2.0, 3.0]
    # Illnesses that end, or do not recur, need no end of follow-up.
    @test test_negative_data(
        rng, one; stop = Inf, other_illness = EpisodicIllness(0.0, 3.0; ill_at_start = 1.0),
        testing = DailyTesting()
    ).time == [0.0, 1.0, 2.0, 3.0, 4.0]
end

@testset "test_negative_data without an end of follow-up" begin
    table = DataFrame(vaccinated = [false, true, false], event_time = [1.0, 2.0, NaN])
    for (illness, person, time, positive) in (
            (0.0, [1, 2], [1.0, 2.0], [true, true]),
            (
                ImmunisingIllness(0.1), [1, 1, 2, 2, 3],
                [1.0, 5.84825436814858, 2.0, 6.669688605370426, 15.494689872825221],
                [true, false, true, false, false],
            ),
            (RecurrentIllness([0.1, 0.1, 0.1]), [1, 2], [1.0, 2.0], [true, true]),
        )
        data = test_negative_data(StableRNG(1), table; stop = Inf, other_illness = illness)
        @test data.person == person
        @test data.time == time
        @test data.vaccinated == table.vaccinated[person]
        @test data.test_positive == positive
    end
    @test_throws r"RecurrentIllness at a positive constant rate needs a finite `stop`" test_negative_data(
        StableRNG(1), table; stop = Inf, other_illness = 0.1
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

@testset "illness that lasts" begin
    @test_throws ArgumentError EpisodicIllness(-0.1, 10.0)
    @test_throws ArgumentError EpisodicIllness(0.1, -1.0)
    @test_throws ArgumentError EpisodicIllness(0.1, Normal(10, 1))
    @test_throws ArgumentError EpisodicIllness(0.1, "ten days")
    @test_throws ArgumentError EpisodicIllness(0.1, 10.0; ill_at_start = 1.5)
    rng = StableRNG(11)
    episodes(illness, start, stop) =
        [InterventionStudies.other_illness_episodes(illness, rng, nothing, false, start, stop) for _ in 1:20_000]

    # Well spells last 1 / rate and illnesses `duration` on average, so the
    # share ill approaches rate * d / (1 + rate * d).
    illness = EpisodicIllness(0.02, Poisson(10))
    ill_on(day) = mean(e -> any(((a, b),) -> a <= day < b, e), episodes(illness, 0.0, 400.0))
    @test ill_on(300.0) ≈ 0.2 / 1.2 atol = 0.01
    @test all(e -> issorted(first.(e)) && all(((a, b),) -> b >= a, e), episodes(illness, 0.0, 100.0))

    # Everyone ill at the start, for a fixed duration, and never again.
    start_only = episodes(EpisodicIllness(0.0, 10.0; ill_at_start = 1.0), 0.0, 50.0)
    @test all(==([(0.0, 10.0)]), start_only)
    # An illness overlapping the window is kept, its onset is not a time in it.
    @test all(==([(0.0, 10.0)]), episodes(EpisodicIllness(0.0, 10.0; ill_at_start = 1.0), 5.0, 50.0))
    @test all(isempty, episodes(EpisodicIllness(0.0, 10.0; ill_at_start = 1.0), 11.0, 50.0))
    @test all(
        isempty,
        InterventionStudies.other_illness_times(EpisodicIllness(0.0, 10.0; ill_at_start = 1.0), rng, nothing, false, 5.0, 50.0)
    )
    # Illnesses without duration start at rate 0.05 over 20 days.
    @test mean(
        length(InterventionStudies.other_illness_times(EpisodicIllness(0.05, 0.0), rng, nothing, false, 10.0, 30.0))
            for _ in 1:20_000
    ) ≈ 1.0 atol = 0.02

    # Illness without a duration of its own ends at its onset.
    @test all(
        e -> all(((a, b),) -> a == b && 10.0 <= a <= 20.0, e), episodes(RecurrentIllness(0.1), 10.0, 20.0)
    )
end

@testset "daily testing" begin
    rng = StableRNG(12)
    tests(timing, illnesses, p; stop = 100.0) =
        InterventionStudies.illness_tests(timing, rng, (;), illnesses, cause -> rand(rng) < p, stop)

    # One test at the onset of each illness.
    @test tests(TestAtOnset(), [(2.0, 9.0, true), (20.5, 30.0, false)], 1.0) == [(2.0, true), (20.5, false)]

    # A test on each day of illness: days 2 to 6 of illness with the infection
    # under study, which lasts until 7, and the first days of another illness
    # starting at 20.5 and lasting 2.5 days.
    @test tests(DailyTesting(), [(2.0, 7.0, true), (20.5, 23.0, false)], 1.0) ==
        [(2.0, true), (3.0, true), (4.0, true), (5.0, true), (6.0, true), (20.5, false), (21.5, false), (22.5, false)]
    # The end of the illness comes from the illnesses passed in, whatever the
    # row of the person holds.
    @test InterventionStudies.illness_tests(DailyTesting(), rng, (;), [(2.0, 5.0, true)], c -> true, 20.0) ==
        [(2.0, true), (3.0, true), (4.0, true)]
    # A test is never after `stop`.
    @test tests(DailyTesting(), [(2.0, 4.5, true)], 1.0; stop = 3.5) == [(2.0, true), (3.0, true)]
    # In the data, the infection lasts until the time in the column `until`.
    @test test_negative_data(
        rng, DataFrame(vaccinated = [false], event_time = [2.0], r = [4.5]);
        stop = 10.0, other_illness = 0.0, testing = DailyTesting(until = :r)
    ).time == [2.0, 3.0, 4.0]
    # Infection that ends at its onset, or before it, gives one chance.
    @test tests(DailyTesting(), [(2.0, 2.0, true)], 1.0) == [(2.0, true)]
    @test tests(DailyTesting(), [(2.0, 1.0, true)], 1.0) == [(2.0, true)]
    @test tests(DailyTesting(), [(1.0, 8.0, false), (2.0, 2.0, true)], 1.0) ==
        [(1.0, false), (2.0, true), (3.0, false), (4.0, false), (5.0, false), (6.0, false), (7.0, false)]
    # An illness that ends at its onset gives one chance of a test.
    @test tests(DailyTesting(), [(20.5, 20.5, false)], 1.0) == [(20.5, false)]
    # Overlapping illnesses are tested once a day, with the cause of the day.
    @test tests(DailyTesting(), [(5.5, 9.2, true), (3.0, 8.0, false)], 1.0) ==
        [(3.0, false), (4.0, false), (5.0, false), (6.0, true), (7.0, true), (8.0, true), (9.0, true)]
    # Illness that ends at its onset is one spell with illness starting at the
    # same time, in either order, and the test then is of the infection.
    @test tests(DailyTesting(), [(5.0, 5.0, true), (5.0, 8.0, false)], 1.0) ==
        [(5.0, true), (6.0, false), (7.0, false)]
    @test tests(DailyTesting(), [(5.0, 8.0, false), (5.0, 5.0, true)], 1.0) ==
        [(5.0, true), (6.0, false), (7.0, false)]
    @test tests(DailyTesting(), [(5.0, 5.0, false), (5.0, 8.0, false)], 1.0) ==
        [(5.0, false), (6.0, false), (7.0, false)]
    # Illnesses that follow on without a gap are one spell, tested once a day
    # from its first onset, and illness ending at the end of the spell is
    # tested then.
    @test tests(DailyTesting(), [(0.0, 2.5, false), (2.5, 4.0, false)], 1.0) ==
        [(0.0, false), (1.0, false), (2.0, false), (3.0, false)]
    @test tests(DailyTesting(), [(0.0, 2.0, false), (2.0, 2.0, true)], 1.0) ==
        [(0.0, false), (1.0, false), (2.0, true)]
    # An illness that no day of its spell covers gets one chance of a test at
    # its onset, inside another illness or at its end.
    @test tests(DailyTesting(), [(0.0, 3.0, false), (1.5, 1.5, true)], 1.0) ==
        [(0.0, false), (1.0, false), (1.5, true), (2.0, false)]
    @test tests(DailyTesting(), [(0.0, 2.5, false), (2.5, 2.5, true)], 1.0) ==
        [(0.0, false), (1.0, false), (2.0, false), (2.5, true)]
    # Two such illnesses at one time give one chance, and an illness that a
    # day after `stop` covers gets none.
    @test tests(DailyTesting(), [(0.0, 3.0, false), (1.5, 1.5, true), (1.5, 1.5, false)], 1.0) ==
        [(0.0, false), (1.0, false), (1.5, true), (2.0, false)]
    @test tests(DailyTesting(), [(0.0, 3.0, false), (2.2, 4.0, true)], 1.0; stop = 2.5) ==
        [(0.0, false), (1.0, false), (2.0, false)]

    # The chance of a test over an illness of d days is 1 - (1 - p)^d.
    p, d = 0.1, 10.0
    ever = mean(!isempty(tests(DailyTesting(), [(0.0, d, false)], p)) for _ in 1:20_000)
    @test ever ≈ 1 - (1 - p)^d atol = 0.01

    # An illness of d days gives ceil(d) chances of a test whatever its onset,
    # with onsets and durations as EpisodicIllness draws them.
    onset = 2.666460197183762
    @test length(tests(DailyTesting(), [(onset, onset + 15.0, false)], 1.0)) == 15
    draws = StableRNG(14)
    @test all(1:200_000) do _
        onset, d = 365 * rand(draws), Float64(rand(draws, Poisson(7)))
        chances = length(tests(DailyTesting(), [(onset, onset + d, false)], 1.0; stop = 400.0))
        chances == max(ceil(Int, d), 1)
    end

    # In the data, each person is tested daily while ill, with the infection
    # under study until their recovery time.
    n = 20_000
    table = DataFrame(
        vaccinated = rand(rng, n) .< 0.5, event_time = fill(NaN, n), recovery_time = fill(NaN, n)
    )
    table.event_time[1:5000] .= 10.0
    table.recovery_time[1:5000] .= 15.0
    data = test_negative_data(
        rng, table; stop = 60.0, other_illness = EpisodicIllness(0.0, 5.0),
        testing = DailyTesting(), care_seeking = 0.2
    )
    @test all(data.test_positive .== (data.person .<= 5000))
    @test all(in((10.0, 11.0, 12.0, 13.0, 14.0)), data.time)
    @test length(unique(data.person)) / 5000 ≈ 1 - 0.8^5 atol = 0.02

    # Infection that ends at the onset of other illness gives one test then,
    # which is positive.
    onset = test_negative_data(
        rng, DataFrame(vaccinated = [false], event_time = [0.0], recovery_time = [0.0]);
        stop = 2.5, other_illness = EpisodicIllness(0.0, 3.0; ill_at_start = 1.0), testing = DailyTesting()
    )
    @test sort(collect(zip(onset.time, onset.test_positive))) == [(0.0, true), (1.0, false), (2.0, false)]
    # Infection that ends at its onset between the days of other illness
    # gives one test at its onset, which is positive.
    inside = test_negative_data(
        rng, DataFrame(vaccinated = [false], event_time = [1.5], recovery_time = [1.5]);
        stop = 2.5, other_illness = EpisodicIllness(0.0, 3.0; ill_at_start = 1.0), testing = DailyTesting()
    )
    @test sort(collect(zip(inside.time, inside.test_positive))) ==
        [(0.0, false), (1.0, false), (1.5, true), (2.0, false)]
end

# A test written outside the package that misses some illness with the
# infection under study.
struct ImperfectTest <: AbstractDiagnosticTest
    sensitivity::Float64
end

InterventionStudies.tests_positive(test::ImperfectTest, rng, person, cause, time) =
    cause && rand(rng) < test.sensitivity

@testset "a test that detects current infection" begin
    rng = StableRNG(13)
    person = (infection_time = 4.0, recovery_time = 10.0)
    infected = InfectionAtTest()
    @test !InterventionStudies.tests_positive(infected, rng, person, false, 3.9)
    @test InterventionStudies.tests_positive(infected, rng, person, false, 4.0)
    @test InterventionStudies.tests_positive(infected, rng, person, false, 9.9)
    @test !InterventionStudies.tests_positive(infected, rng, person, true, 10.0)
    @test !InterventionStudies.tests_positive(infected, rng, (infection_time = missing, recovery_time = missing), false, 5.0)
    @test InterventionStudies.tests_positive(CauseOfIllness(), rng, person, true, 20.0)
    @test !InterventionStudies.tests_positive(CauseOfIllness(), rng, person, false, 5.0)

    # An infection that ends when it starts, or before, is present at its
    # start alone, as the illness it causes covers its onset under daily
    # testing.
    for recovery in (0.0, -1.0)
        table = DataFrame(
            vaccinated = [false], event_time = [0.0], infection_time = [0.0], recovery_time = [recovery]
        )
        for test in (CauseOfIllness(), InfectionAtTest())
            data = test_negative_data(
                rng, table; stop = 2.5, other_illness = 0.0, testing = DailyTesting(), test
            )
            @test collect(zip(data.time, data.test_positive)) == [(0.0, true)]
        end
        ended = (infection_time = 0.0, recovery_time = recovery)
        @test !InterventionStudies.tests_positive(infected, rng, ended, false, -0.1)
        @test !InterventionStudies.tests_positive(infected, rng, ended, false, 0.1)
    end

    # Everyone is ill from another cause from day 0 to 20, and the first half
    # are infected, without illness, from day 5 to 12. Their tests on those
    # days are positive under InfectionAtTest, and all negative by cause.
    n = 2000
    table = DataFrame(
        vaccinated = falses(n), event_time = fill(NaN, n),
        infection_time = [i <= 1000 ? 5.0 : NaN for i in 1:n], recovery_time = fill(12.0, n)
    )
    illness = EpisodicIllness(0.0, 20.0; ill_at_start = 1.0)
    data = test_negative_data(
        rng, table; stop = 30.0, other_illness = illness, testing = DailyTesting(),
        test = InfectionAtTest()
    )
    @test nrow(data) == 20n
    @test data.test_positive == ((data.person .<= 1000) .& (5.0 .<= data.time .< 12.0))
    by_cause = test_negative_data(rng, table; stop = 30.0, other_illness = illness, testing = DailyTesting())
    @test !any(by_cause.test_positive)

    table.event_time = table.infection_time
    imperfect = test_negative_data(rng, table; stop = 30.0, other_illness = 0.0, test = ImperfectTest(0.7))
    @test nrow(imperfect) == 1000
    @test mean(imperfect.test_positive) ≈ 0.7 atol = 0.05
end

@testset "every infected person needs the times the testing or the test reads" begin
    rng = StableRNG(15)
    table = DataFrame(
        vaccinated = [false, true, false], event_time = [1.0, 2.0, NaN],
        infection_time = [1.0, 2.0, NaN], recovery_time = [3.5, 4.0, NaN]
    )
    data = test_negative_data(
        rng, table; stop = 10.0, other_illness = 0.0, testing = DailyTesting(), test = InfectionAtTest()
    )
    @test collect(zip(data.person, data.time, data.test_positive)) ==
        [(1, 1.0, true), (1, 2.0, true), (1, 3.0, true), (2, 2.0, true), (2, 3.0, true)]
    # An infection that never ends, as person_table gives for a case that
    # reaches no terminal step, or without an end, is an error: it would
    # otherwise be tested until `stop`, or present at its onset alone.
    for (recovery, n) in (([Inf, NaN, NaN], "2 people"), ([Inf, 4.0, NaN], "1 person"), ([3.5, missing, NaN], "1 person"))
        table.recovery_time = recovery
        for (testing, test) in ((DailyTesting(), CauseOfIllness()), (TestAtOnset(), InfectionAtTest()))
            @test_throws Regex("`recovery_time` as the end of infection.*not finite for $n.*terminal step") test_negative_data(
                rng, table; stop = 10.0, other_illness = 0.0, testing, test
            )
        end
    end
    @test_throws r"`until` as the end.*1 person" test_negative_data(
        rng, rename(table, :recovery_time => :until); stop = 10.0, other_illness = 0.0,
        testing = DailyTesting(until = :until)
    )
    # The same holds for the start of infection, which is `missing` or `NaN`.
    table.recovery_time = [3.5, 4.0, NaN]
    for (infection, n) in (([NaN, 2.0, NaN], "1 person"), ([missing, missing, NaN], "2 people"))
        table.infection_time = infection
        @test_throws Regex("`infection_time` as the start of infection.*`missing` or `NaN` for $n") test_negative_data(
            rng, table; stop = 10.0, other_illness = 0.0, test = InfectionAtTest()
        )
    end
    # An infection without illness needs an end when the test reads it, and a
    # person whom both rules reach is counted once.
    table.infection_time = [1.0, 2.0, 3.0]
    table.recovery_time = [Inf, 4.0, Inf]
    @test_throws r"`recovery_time` as the end of infection.*not finite for 2 people" test_negative_data(
        rng, table; stop = 10.0, other_illness = 0.0, test = InfectionAtTest()
    )
    @test_throws r"`recovery_time` as the end of infection.*not finite for 2 people" test_negative_data(
        rng, table; stop = 10.0, other_illness = 0.0, testing = DailyTesting(), test = InfectionAtTest()
    )
    table.recovery_time = [3.5, 4.0, missing]
    @test_throws r"`recovery_time` as the end of infection.*not finite for 1 person" test_negative_data(
        rng, table; stop = 10.0, other_illness = 0.0, test = InfectionAtTest()
    )
    # Testing by cause reads the end of illness with the infection alone.
    @test nrow(test_negative_data(rng, table; stop = 10.0, other_illness = 0.0, testing = DailyTesting())) == 5
    # A person without an event time or a start of infection, or excluded,
    # needs neither.
    table.infection_time = [1.0, 2.0, NaN]
    table.recovery_time = [3.5, Inf, NaN]
    table.excluded = [false, true, false]
    @test nrow(
        test_negative_data(
            rng, table; stop = 10.0, other_illness = 0.0, testing = DailyTesting(),
            test = InfectionAtTest(), exclude = :excluded
        )
    ) == 3
    @test_throws r"`recovered_time`.*not a column" test_negative_data(
        rng, table; stop = 10.0, other_illness = 0.0, testing = DailyTesting(until = :recovered_time)
    )
    # Neither is read by default.
    table.infection_time = [missing, missing, NaN]
    @test nrow(test_negative_data(rng, table; stop = 10.0, other_illness = 0.0)) == 2
end

# A timing written outside the package that records the illnesses it is
# given and tests as another timing does.
struct RecordedTiming{T <: AbstractTestTiming} <: AbstractTestTiming
    timing::T
    illnesses::Dict{Int, Vector{Tuple{Float64, Float64, Bool}}}
end

RecordedTiming(timing) = RecordedTiming(timing, Dict{Int, Vector{Tuple{Float64, Float64, Bool}}}())

function InterventionStudies.illness_tests(r::RecordedTiming, rng, person, illnesses, seeks_care, stop)
    r.illnesses[person.id] = copy(illnesses)
    return InterventionStudies.illness_tests(r.timing, rng, person, illnesses, seeks_care, stop)
end

InterventionStudies.infection_end_column(r::RecordedTiming) = InterventionStudies.infection_end_column(r.timing)

@testset "the testing setting leaves each person's illnesses unchanged" begin
    n = 600
    infected = [i % 3 == 0 for i in 1:n]
    table = DataFrame(
        id = 1:n, vaccinated = isodd.(1:n), event_time = [x ? 10.0 : NaN for x in infected],
        infection_time = [x ? 8.0 : NaN for x in infected], recovery_time = [x ? 16.0 : NaN for x in infected]
    )
    illness = EpisodicIllness(0.05, Poisson(4); ill_at_start = 0.1)
    function setting(table, timing; kwargs...)
        recorded = RecordedTiming(timing)
        data = test_negative_data(
            StableRNG(21), table; stop = 60.0, other_illness = illness, testing = recorded,
            columns = (:id,), kwargs...
        )
        return recorded.illnesses, data
    end
    at_onset, onset_data = setting(table, TestAtOnset())
    daily, daily_data = setting(table, DailyTesting(); care_seeking = 0.3, test = InfectionAtTest())
    imperfect, _ = setting(table, DailyTesting(); care_seeking = (v, cause) -> cause ? 0.9 : 0.2, test = ImperfectTest(0.5))
    @test sum(e -> count(!last, e), values(at_onset)) > n
    @test nrow(daily_data) != nrow(onset_data)
    # Daily testing reads the end of infection, which ends the illness from
    # the infection under study; testing at onset reads no end, which is NaN.
    @test all(e -> all(((o, r, c),) -> !c || (o, r) == (10.0, 16.0), e), values(daily))
    @test all(e -> all(((o, r, c),) -> !c || (o == 10.0 && isnan(r)), e), values(at_onset))
    end_unknown(illnesses) = Dict(k => [(o, c ? NaN : r, c) for (o, r, c) in e] for (k, e) in illnesses)
    @test isequal(end_unknown(daily), at_onset)
    @test imperfect == daily

    # Nor do the tests of a person depend on the other people in the table.
    tests_of(d) = Dict(first(g.id) => sort(collect(zip(g.time, g.test_positive))) for g in groupby(d, :id))
    _, half_data = setting(table[1:2:end, :], DailyTesting(); care_seeking = 0.3, test = InfectionAtTest())
    all_tests = tests_of(daily_data)
    @test all(all_tests[id] == tests for (id, tests) in tests_of(half_data))
end

# A timing written outside the package that tests on the second day of
# illness, and the same timing reading the end of infection from the table.
struct SecondDay <: AbstractTestTiming end
struct SecondDayToEnd <: AbstractTestTiming end

function second_day_tests(rng, person, illnesses, seeks_care, stop)
    return [(o + 1, c) for (o, r, c) in illnesses if o + 1 < r && o + 1 <= stop && seeks_care(c)]
end

InterventionStudies.illness_tests(::SecondDay, rng, person, illnesses, seeks_care, stop) =
    second_day_tests(rng, person, illnesses, seeks_care, stop)
InterventionStudies.illness_tests(::SecondDayToEnd, rng, person, illnesses, seeks_care, stop) =
    second_day_tests(rng, person, illnesses, seeks_care, stop)
InterventionStudies.infection_end_column(::SecondDayToEnd) = :recovery_time

# Timings written outside the package that wrap another and forward both
# columns: one passes the illnesses through, one clips the illness from the
# infection under study to its first two days.
struct Logged <: AbstractTestTiming
    inner::Any
end

struct FirstTwoDays <: AbstractTestTiming
    inner::Any
end

InterventionStudies.illness_tests(l::Logged, rng, person, ill, sc, stop) =
    InterventionStudies.illness_tests(l.inner, rng, person, ill, sc, stop)
InterventionStudies.illness_tests(f::FirstTwoDays, rng, person, ill, sc, stop) =
    InterventionStudies.illness_tests(f.inner, rng, person, [(o, c ? min(r, o + 2) : r, c) for (o, r, c) in ill], sc, stop)

for T in (Logged, FirstTwoDays)
    @eval InterventionStudies.infection_start_column(t::$T) = InterventionStudies.infection_start_column(t.inner)
    @eval InterventionStudies.infection_end_column(t::$T) = InterventionStudies.infection_end_column(t.inner)
end

# A timing and a test written outside the package that wrap another and
# forward neither column.
struct Unforwarded <: AbstractTestTiming
    inner::Any
end

struct UnforwardedTest <: AbstractDiagnosticTest
    inner::Any
end

InterventionStudies.illness_tests(u::Unforwarded, rng, person, ill, sc, stop) =
    InterventionStudies.illness_tests(u.inner, rng, person, ill, sc, stop)
InterventionStudies.tests_positive(u::UnforwardedTest, rng, person, cause, time) =
    InterventionStudies.tests_positive(u.inner, rng, person, cause, time)

# Illness from other causes written outside the package with no end.
struct NoEnd <: AbstractOtherIllness end
InterventionStudies.other_illness_times(::NoEnd, rng, person, v, start, stop) = [3.0]
InterventionStudies.other_illness_episodes(::NoEnd, rng, person, v, start, stop) = [(3.0, NaN)]

# A test written outside the package that is positive from the start of
# infection, with no end.
struct SinceInfection <: AbstractDiagnosticTest end

function InterventionStudies.tests_positive(::SinceInfection, rng, person, cause, time)
    from = person.infection_time
    return !ismissing(from) && from <= time
end

InterventionStudies.infection_start_column(::SinceInfection) = :infection_time

@testset "timings and tests written outside the package read the infection" begin
    rng = StableRNG(16)
    table = DataFrame(
        vaccinated = [false, true, false], event_time = [1.0, 2.0, 3.0],
        infection_time = [0.5, 1.5, 2.5], recovery_time = [4.0, 2.5, 3.0]
    )
    # The illness from the infection under study ends at the end of infection
    # for a timing that reads it: a test on the second day of illness when the
    # person is still infected then.
    data = test_negative_data(rng, table; stop = 10.0, other_illness = 0.0, testing = SecondDayToEnd())
    @test collect(zip(data.person, data.time, data.test_positive)) == [(1, 2.0, true)]
    table.recovery_time = [4.0, Inf, 3.0]
    @test_throws r"`recovery_time` as the end of infection.*not finite for 1 person" test_negative_data(
        rng, table; stop = 10.0, other_illness = 0.0, testing = SecondDayToEnd()
    )
    # Without the method, the end of the illness is unknown, and no second
    # day of illness is known to come before it.
    @test nrow(test_negative_data(rng, table; stop = 10.0, other_illness = 0.0, testing = SecondDay())) == 0

    # A timing that wraps DailyTesting tests on the days of the illness it
    # passes on.
    one = DataFrame(vaccinated = [false], event_time = [2.0], infection_time = [1.0], recovery_time = [6.0])
    one_tests(testing) = test_negative_data(StableRNG(1), one; stop = 20.0, other_illness = 0.0, testing).time
    @test one_tests(Logged(DailyTesting())) == [2.0, 3.0, 4.0, 5.0]
    @test one_tests(FirstTwoDays(DailyTesting())) == [2.0, 3.0]
    # A wrapper that forwards neither column stops with an error, as the
    # days of illness would otherwise end at its onset.
    @test_throws r"DailyTesting needs the end of every illness.*forwards `infection_end_column`" one_tests(
        Unforwarded(DailyTesting())
    )
    # Illness from another cause with no end is an error of its own, also in
    # a person who was never infected.
    @test_throws r"`other_illness_episodes` gave an illness from another cause a `NaN` end" test_negative_data(
        StableRNG(1), DataFrame(vaccinated = [false], event_time = [NaN], infection_time = [NaN], recovery_time = [NaN]);
        stop = 10.0, other_illness = NoEnd(), testing = DailyTesting()
    )
    # A test that wraps InfectionAtTest without forwarding stops at the test
    # of an infected person with no end of infection.
    one.recovery_time = [NaN]
    @test_throws r"InfectionAtTest needs a finite `recovery_time`.*infected at 1.0 has `NaN`" test_negative_data(
        StableRNG(1), one; stop = 20.0, other_illness = 0.0, test = UnforwardedTest(InfectionAtTest())
    )

    # A test that reads the start of infection gets the same check as
    # InfectionAtTest.
    table.recovery_time = [4.0, 2.5, 3.0]
    data = test_negative_data(rng, table; stop = 10.0, other_illness = 0.0, test = SinceInfection())
    @test data.test_positive == [true, true, true]
    table.infection_time = [0.5, missing, NaN]
    for test in (SinceInfection(), InfectionAtTest())
        @test_throws r"`infection_time` as the start of infection.*`missing` or `NaN` for 2 people" test_negative_data(
            rng, table; stop = 10.0, other_illness = 0.0, test
        )
    end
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

    # A person with two positive tests keeps the earlier one, and every
    # negative test of a person is kept for some seed.
    two = DataFrame(
        person = [2, 2, 3, 3, 3], time = [5.0, 3.0, 1.0, 2.0, 3.0],
        test_positive = [true, true, false, false, false], row = 1:5
    )
    @test one_test_per_person(StableRNG(1), two).row[1] == 2
    @test issorted(one_test_per_person(StableRNG(1), two).row)
    @test Set(one_test_per_person(StableRNG(seed), two).row[2] for seed in 1:30) == Set([3, 4, 5])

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
    m = match_test_negatives(rng, data; strata = :age, ratio = 2)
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
    @test nrow(match_test_negatives(rng, lone; strata = :age)) == 0

    # Each test-negative is used once.
    many = DataFrame(test_positive = vcat(fill(true, 5), fill(false, 3)), s = 1)
    m = match_test_negatives(rng, many; strata = :s)
    @test count(m.test_positive) == 3
    @test count(.!m.test_positive) == 3

    @test_throws ArgumentError match_test_negatives(rng, many; strata = :s, ratio = 0)
    @test_throws ArgumentError match_test_negatives(rng, many; strata = :s, person = :s)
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
        m = match_test_negatives(rng, data; strata = :s, person = :person, time = :time)
        @test m.person == [1, 2]
    end
    # An earlier positive test can be paired with a later negative one.
    data.time = [1.0, 2.0, 3.0]
    seen = Set{Int}()
    for _ in 1:50
        m = match_test_negatives(rng, data; strata = :s, person = :person, time = :time)
        push!(seen, m.person[2])
    end
    @test seen == Set([1, 2])
    # With only the person's own earlier negative available, no match remains.
    only = data[1:2, :]
    only.time = [2.0, 1.0]
    @test nrow(match_test_negatives(rng, only; strata = :s, person = :person, time = :time)) == 0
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

@testset "match_test_negatives pairs a negative with a positive of the person at the same time" begin
    rng = StableRNG(6)
    data = DataFrame(test_positive = [true, false], person = [1, 1], time = [5.0, 5.0], s = 1)
    m = match_test_negatives(rng, data; strata = :s, person = :person, time = :time)
    @test m.test_positive == [true, false]
    data.time = [5.0, 4.0]
    @test nrow(match_test_negatives(rng, data; strata = :s, person = :person, time = :time)) == 0
    data.time = [5.0, 6.0]
    @test nrow(match_test_negatives(rng, data; strata = :s, person = :person, time = :time)) == 2
end

@testset "cohort_data at the edges of follow-up" begin
    table = DataFrame(vaccinated = [true, false, true])
    tests = DataFrame(person = [1, 2, 3], time = [2.0, prevfloat(2.0), 10.0], test_positive = true)
    data = cohort_data(table, tests; start = 2.0, stop = 10.0)
    @test data.event == [true, true]
    @test data.time == [0.0, 8.0]
    @test data.arm == ["intervention", "intervention"]
end

@testset "the causes of care seeking in test_negative_data draw separately" begin
    n = 400
    table(event_time) = DataFrame(id = 1:n, vaccinated = iseven.(1:n), event_time = fill(event_time, n))
    tests(event_time) = test_negative_data(
        StableRNG(11), table(event_time); stop = 30.0, other_illness = 0.1, care_seeking = 0.5
    )
    infected, uninfected = tests(10.0), tests(NaN)
    negatives = infected[.!infected.test_positive, [:person, :time]]
    @test negatives == uninfected[:, [:person, :time]]
    @test any(infected.test_positive)
    @test !any(uninfected.test_positive)
    @test nrow(negatives) > 100
end

@testset "care_seeking functions must return probabilities" begin
    people = DataFrame(vaccinated = [true, false], event_time = [1.0, 2.0])
    for p in (1.5, -0.1, NaN)
        @test_throws ArgumentError test_negative_data(
            StableRNG(1), people; stop = 10.0, other_illness = 0.0, care_seeking = v -> p
        )
        @test_throws ArgumentError test_negative_data(
            StableRNG(1), people; stop = 10.0, other_illness = 0.0, care_seeking = (v, positive) -> p
        )
    end
end
