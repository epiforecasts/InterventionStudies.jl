using EpiBranch
using DataFrames
using Distributions
using StableRNGs
using Statistics

# Communities that are labels in one well-mixed population share one force of
# infection at each time, so a Cox model on calendar time compares vaccinated
# and unvaccinated person-time at the same force of infection and recovers
# the efficacy of a leaky vaccine while the epidemic rises and falls.
@testset "EpiBranch stepped-wedge trial with a Cox analysis" begin
    efficacy = 0.6
    outbreak = ModelSpec(
        HomogeneousProcess(; transmission_rate = 2.0, population_size = 10_000);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(2.0), terminal = true),
        ],
        attributes = groups(20; key = :community)
    )
    design = SteppedWedge(steps = 4, first_step = 3.0, step_length = 3.0)
    model = add_design(outbreak, design, when -> MassVaccination(; eligibility_time = when, leaky_efficacy = efficacy))
    estimates = Float64[]
    for seed in 1:10
        state = simulate(model; n_initial = 20, rng = StableRNG(seed))
        data = trial_data(state, design; end_of_follow_up = 200.0)
        @test Set(data.arm) == Set(["control", "intervention"])
        @test all(length(unique(g.entry[g.arm .== "intervention"])) <= 1 for g in groupby(data, :cluster))
        push!(estimates, estimate_effect(CoxHazardRatio(entry = :entry), data).effect)
    end
    @test median(estimates) ≈ efficacy atol = 0.03
end

@testset "permutation test" begin
    # With no effect and independent outcomes the p-value is uniform, so it
    # falls below 0.1 in about a tenth of trials.
    rng = StableRNG(31)
    design = ClusterRandomised()
    small = 0
    for _ in 1:100
        table = DataFrame(
            arm = repeat(vcat(fill("intervention", 5), fill("control", 5)); inner = 20),
            cluster = repeat(1:10; inner = 20), eligible = trues(200),
            event_time = ifelse.(rand(rng, 200) .< 0.3, 1.0, NaN),
        )
        r = permutation_test(
            rng, table, design, ClusterRiskRatio(); allocation_column = :arm,
            n_permutations = 99, end_of_follow_up = 2.0
        )
        small += r.p_value <= 0.1
    end
    @test 0.03 <= small / 100 <= 0.2
    bad = DataFrame(arm = ["intervention", "control"], cluster = [1, 1], eligible = [true, true], event_time = [1.0, NaN])
    @test_throws ArgumentError permutation_test(rng, bad, design, ClusterRiskRatio(); allocation_column = :arm, end_of_follow_up = 2.0)
    valid = DataFrame(
        arm = repeat(["intervention", "control"]; inner = 20), cluster = repeat(1:2; inner = 20),
        eligible = trues(40), event_time = fill(NaN, 40),
    )
    @test_throws ArgumentError permutation_test(
        rng, valid, ClusterRandomised(), ClusterRiskRatio();
        allocation_column = :arm, n_permutations = 0, end_of_follow_up = 2.0
    )
end

@testset "permutation test with every case in one arm" begin
    cluster = repeat(1:6; inner = 20)
    arm = [c <= 3 ? "intervention" : "control" for c in cluster]
    event_time = [c >= 4 && i % 20 < 5 ? 5.0 : NaN for (i, c) in enumerate(cluster)]
    table = DataFrame(; cluster, arm, event_time, eligible = true)
    design = ClusterRandomised(; cluster = :cluster)
    r = permutation_test(
        StableRNG(1), table, design, AttackRateRatio();
        allocation_column = :arm, end_of_follow_up = 30.0, n_permutations = 999
    )
    @test r.z == Inf
    @test 0.05 < r.p_value < 0.15
    none = DataFrame(table; copycols = true)
    none.event_time .= NaN
    r0 = permutation_test(
        StableRNG(1), none, design, AttackRateRatio();
        allocation_column = :arm, end_of_follow_up = 30.0, n_permutations = 99
    )
    @test r0.z == 0
    @test r0.p_value == 1
end

@testset "person_table checks the design against the simulation" begin
    outbreak = ModelSpec(
        HomogeneousProcess(; transmission_rate = 2.0, population_size = 2000);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(2.0), terminal = true),
        ],
        attributes = groups(20; key = :community)
    )
    wedge = SteppedWedge(steps = 4, first_step = 3.0, step_length = 3.0)
    vaccinate(when) = MassVaccination(; eligibility_time = when, leaky_efficacy = 0.6)
    state = simulate(add_design(outbreak, wedge, vaccinate); n_initial = 20, rng = StableRNG(1))
    @test_throws ArgumentError person_table(state, ClusterRandomised())
    @test_throws ArgumentError trial_data(state, IndividuallyRandomised(); end_of_follow_up = 100.0)
    @test_throws ArgumentError person_table(state, SteppedWedge(steps = 3, first_step = 3.0, step_length = 3.0))
    @test nrow(person_table(state, SteppedWedge(steps = 4, first_step = 3.0, step_length = 3.0))) > 0
    plain = simulate(outbreak; n_initial = 20, rng = StableRNG(1))
    @test_throws ArgumentError person_table(plain, wedge)
    @test_throws ArgumentError person_table(plain, RingTrial())
    ringed = simulate(add_design(outbreak, IndividuallyRandomised(), vaccinate); n_initial = 20, rng = StableRNG(1))
    @test_throws ArgumentError person_table(ringed, RingTrial())
end
