using DataFrames
using StableRNGs
using Statistics

# Serology at the end of follow-up, as a way of finding cases written outside
# the package would be: every infection is found, at one visit to each
# household.
struct Serology <: AbstractCaseFinding end
InterventionStudies.find_case(::Serology, rng, onset) = (case = !isnan(onset), visits = 0)
InterventionStudies.scheduled_visits(::Serology) = 1

@testset "finding cases in a household study" begin
    data = DataFrame(
        arm = ["control", "control", "intervention", "intervention"],
        cluster = [1, 1, 2, 2],
        time = [3.0, 10.0, 1.0, 10.0],
        event = [true, false, true, false],
    )

    @testset "symptom reports" begin
        perfect = find_cases(StableRNG(1), data, SymptomReports(sensitivity = 1, specificity = 1))
        @test perfect.event == data.event
        @test perfect.truly_infected == data.event
        missed = find_cases(StableRNG(1), data, SymptomReports(sensitivity = 0, specificity = 1))
        @test arm_counts(missed).cases_intervention == 0
        @test arm_counts(missed).cases_control == 0
        @test perfect.visits == zeros(Int, 4)
        @test perfect.arm == data.arm
        @test perfect.cluster == data.cluster
        @test !hasproperty(perfect, :time)
        @test !any(find_cases(StableRNG(1), data, SymptomReports(sensitivity = 0, specificity = 1)).event)
        @test find_cases(StableRNG(1), data, SymptomReports(sensitivity = 0, specificity = 0)).event ==
            .!data.event
    end

    @testset "home visits" begin
        # Specimens are positive from onset until two days later.
        shedding(t) = 0 <= t <= 2 ? 1.0 : 0.0
        day4 = find_cases(StableRNG(1), data, HomeVisits([4.0]; detection = shedding))
        @test day4.event == [true, false, false, false]
        @test day4.truly_infected == data.event
        @test day4.visits == zeros(Int, 4)
        @test find_cases(StableRNG(1), data, HomeVisits([0.5]; detection = shedding)).event == falses(4)
        @test find_cases(StableRNG(1), data, HomeVisits([2.0, 4.0]; detection = shedding)).event ==
            data.event
        @test find_cases(StableRNG(1), data, HomeVisits([4.0]; detection = 1.0)).event == data.event
        # A visit on day 2 is before the onset on day 3 and after that on day 1.
        @test find_cases(StableRNG(1), data, HomeVisits([2.0]; detection = 1.0)).event ==
            [false, false, true, false]
        @test find_cases(StableRNG(1), data, HomeVisits([4.0]; detection = 0.0, specificity = 0.0)).event ==
            .!data.event
        @test InterventionStudies.scheduled_visits(HomeVisits([2.0, 4.0]; detection = 1.0)) == 2
    end

    @testset "triggered visits" begin
        everyone = SymptomReports(sensitivity = 1, specificity = 0)
        visited = find_cases(StableRNG(1), data, TriggeredVisits(everyone))
        @test visited.event == data.event
        @test visited.visits == ones(Int, 4)
        nobody = SymptomReports(sensitivity = 0, specificity = 1)
        @test find_cases(StableRNG(1), data, TriggeredVisits(nobody)).visits == zeros(Int, 4)
        # The specimen is taken `delay` after onset.
        early(t) = t <= 1 ? 1.0 : 0.0
        @test find_cases(StableRNG(1), data, TriggeredVisits(everyone; detection = early, delay = 1.0)).event ==
            data.event
        @test !any(find_cases(StableRNG(1), data, TriggeredVisits(everyone; detection = early, delay = 2.0)).event)
        @test InterventionStudies.scheduled_visits(TriggeredVisits(everyone)) == 0
    end

    @testset "the share of contacts counted as cases" begin
        n = 40_000
        infected = repeat([true, false, false, false]; outer = n ÷ 4)
        large = DataFrame(
            cluster = repeat(1:(n ÷ 4); inner = 4),
            time = ifelse.(infected, 3.0, 10.0), event = infected
        )
        risk = 0.25
        reports = SymptomReports(sensitivity = 0.68, specificity = 0.86)
        found = find_cases(StableRNG(2), large, reports)
        expected = risk * 0.68 + (1 - risk) * 0.14
        @test mean(found.event) ≈ expected atol = 4 * sqrt(expected * (1 - expected) / n)

        # Two specimens of an infected contact, positive with probability 0.5
        # one day after onset and 0.2 three days after.
        detection(t) = t < 2 ? 0.5 : 0.2
        found = find_cases(StableRNG(3), large, HomeVisits([4.0, 6.0]; detection, specificity = 0.9))
        expected = risk * (1 - 0.5 * 0.8) + (1 - risk) * (1 - 0.9^2)
        @test mean(found.event) ≈ expected atol = 4 * sqrt(expected * (1 - expected) / n)

        found = find_cases(StableRNG(4), large, TriggeredVisits(reports; detection = 0.8))
        expected = risk * 0.68 * 0.8
        @test mean(found.event) ≈ expected atol = 4 * sqrt(expected * (1 - expected) / n)
        @test !any(found.event .& .!found.truly_infected)
        visits = risk * 0.68 + (1 - risk) * 0.14
        @test mean(found.visits) ≈ visits atol = 4 * sqrt(visits * (1 - visits) / n)
    end

    @testset "a way of finding cases written outside the package" begin
        found = find_cases(StableRNG(1), data, Serology())
        @test found.event == data.event
        @test InterventionStudies.scheduled_visits(Serology()) == 1
    end

    @testset "arguments" begin
        @test_throws ArgumentError SymptomReports(sensitivity = 1.2, specificity = 1)
        @test_throws ArgumentError HomeVisits(Float64[]; detection = 1.0)
        @test_throws ArgumentError HomeVisits([1.0]; detection = 1.5)
        @test_throws ArgumentError HomeVisits([1.0]; detection = 1.0, specificity = -0.1)
        @test_throws ArgumentError TriggeredVisits(SymptomReports(sensitivity = 1, specificity = 1); specificity = 2)
    end

    @testset "positional constructors" begin
        # A number for the detection probability is checked and used the same
        # way whether it is given by position or by keyword.
        for (positional, keyword) in (
                (HomeVisits([4.0], 0.5, 1.0), HomeVisits([4.0]; detection = 0.5)),
                (
                    TriggeredVisits(SymptomReports(1, 1), 0.5, 0.0, 1.0),
                    TriggeredVisits(SymptomReports(1, 1); detection = 0.5),
                ),
            )
            @test find_cases(StableRNG(2), data, positional).event ==
                find_cases(StableRNG(2), data, keyword).event
        end
        @test_throws ArgumentError HomeVisits([1.0], 1.5, 1.0)
        @test_throws ArgumentError TriggeredVisits(SymptomReports(1, 1), 1.5, 0.0, 1.0)
    end

    @testset "the cost of a study" begin
        # Klick, Leung and Cowling (2012): US$360 to recruit a household and
        # US$120 for a home visit.
        @test affordable_households(100_000; enrolment_cost = 360) == 277
        @test affordable_households(100_000; enrolment_cost = 360, visit_cost = 120, visits = 1) == 208
        @test affordable_households(100_000; enrolment_cost = 360, visit_cost = 120, visits = 3) == 138
        @test affordable_households(100_000; enrolment_cost = 360, visit_cost = 120, visits = 0.5) == 238
        @test affordable_households(100; enrolment_cost = 360) == 0
        @test_throws ArgumentError affordable_households(100; enrolment_cost = 0)
        @test_throws ArgumentError affordable_households(-1; enrolment_cost = 1)
        @test_throws ArgumentError affordable_households(100; enrolment_cost = 360, visits = -1)

        costs = (enrolment_cost = 360, visit_cost = 120)
        reports = SymptomReports(sensitivity = 1, specificity = 1)
        @test InterventionStudies.scheduled_visits(reports) == 0
        struct ForgetsVisits <: AbstractCaseFinding end
        InterventionStudies.find_case(::ForgetsVisits, rng, onset) = (case = true, visits = 0)
        @test_throws MethodError study_cost(find_cases(StableRNG(1), data, ForgetsVisits()), ForgetsVisits(); costs...)
        @test study_cost(find_cases(StableRNG(1), data, reports), reports; costs...) == 2 * 360
        visits = HomeVisits([5.0, 7.0]; detection = 1.0)
        @test study_cost(find_cases(StableRNG(1), data, visits), visits; costs...) == 2 * (360 + 2 * 120)
        # One visit for each of the two contacts who report.
        triggered = TriggeredVisits(reports)
        @test study_cost(find_cases(StableRNG(1), data, triggered), triggered; costs...) == 2 * 360 + 2 * 120
        @test study_cost(find_cases(StableRNG(1), data, Serology()), Serology(); costs...) == 2 * (360 + 120)

        # Household 2 is recruited, but its only other member is a co-primary
        # case, which leaves it out of the contacts followed.
        raw = DataFrame(
            household = [1, 1, 1, 2, 2, 3, 3, 3],
            event_time = [1.0, 1.5, NaN, 2.0, 2.2, 1.0, NaN, 4.0],
        )
        followed = case_ascertained_data(
            StableRNG(1), raw; arm = nothing, coprimary_window = 1.0, follow_up = 10.0
        )
        @test sort(unique(followed.cluster)) == [1, 3]
        found = find_cases(StableRNG(1), followed, visits)
        @test study_cost(found, visits; costs...) == 2 * (360 + 2 * 120)
        @test study_cost(found, visits; households = 3, costs...) == 3 * (360 + 2 * 120)
        @test_throws ArgumentError study_cost(found, visits; households = 1, costs...)
        # A study kept within its budget costs no more than the budget.
        n = affordable_households(5_000; visits = 2, costs...)
        @test n * (360 + 2 * 120) <= 5_000 < (n + 1) * (360 + 2 * 120)
    end
end

@testset "each contact draws from a stream of their own" begin
    n = 200
    data = DataFrame(
        arm = fill("control", n), cluster = 1:n, time = fill(2.0, n),
        event = isodd.(1:n)
    )
    # A specimen is drawn only after a report, so the number of draws differs
    # between infected contacts and others.
    method = TriggeredVisits(SymptomReports(; sensitivity = 0.8, specificity = 0.7); detection = 0.6)
    base = find_cases(StableRNG(4), data, method)
    changed = copy(data)
    changed.event[1] = false
    other = find_cases(StableRNG(4), changed, method)
    @test other.event[2:end] == base.event[2:end]
end

@testset "contacts draw from streams keyed by their id" begin
    table = DataFrame(
        household = repeat(1:50; inner = 2), arm = repeat([true, false], 50),
        event_time = vcat([[1.0, isodd(h) ? 5.0 : NaN] for h in 1:50]...)
    )
    # Household 1 has no case in the other scenario and is not brought in.
    other = copy(table)
    other.event_time[other.household .== 1] .= NaN
    method = TriggeredVisits(SymptomReports(; sensitivity = 0.8, specificity = 0.7); detection = 0.6)
    found(table) = find_cases(
        StableRNG(1), case_ascertained_data(StableRNG(2), table; follow_up = 10.0), method
    )
    base, fewer = found(table), found(other)
    @test fewer.cluster == filter(!=(1), base.cluster)
    @test fewer.event == base.event[base.cluster .!= 1]
    @test fewer.visits == base.visits[base.cluster .!= 1]

    data = DataFrame(cluster = [1, 1], id = [1, 1], time = [1.0, 2.0], event = [true, false])
    @test_throws ArgumentError find_cases(StableRNG(1), data, method)
    @test_throws ArgumentError find_cases(StableRNG(1), data, method; id = :cluster)
    data.id = [missing, 2]
    @test_throws ArgumentError find_cases(StableRNG(1), data, method)
    # Without the column, each contact is keyed by row.
    @test nrow(find_cases(StableRNG(1), select(data, Not(:id)), method)) == 2
end

@testset "detection functions must return probabilities" begin
    data = DataFrame(time = [1.0, 1.0], event = [true, true])
    for p in (1.5, -0.1, NaN)
        @test_throws ArgumentError find_cases(StableRNG(1), data, HomeVisits([5.0]; detection = t -> p))
    end
end
