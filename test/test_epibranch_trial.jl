using EpiBranch
using Distributions
using StableRNGs

function homogeneous_trial(design; efficacy, mode, n = 3000, r0 = 2.0)
    base = ModelSpec(
        HomogeneousProcess(; transmission_rate = r0, population_size = n);
        progression = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
    )
    return add_design(base, design; efficacy, mode)
end

@testset "EpiBranch trial with a Cox analysis" begin
    design = IndividuallyRandomised()
    model = homogeneous_trial(design; efficacy = 0.6, mode = LeakyMode())
    state = simulate(model; n_initial = 10, rng = StableRNG(2))
    data = trial_data(state, design; end_of_follow_up = 100.0)
    @test nrow(data) == 3000 - 10
    @test Set(data.arm) == Set(["vaccine", "control"])
    @test all(data.time .>= 0)

    # Both arms share one force of infection, so the Cox estimate recovers the
    # efficacy of a leaky vaccine whatever the shape of the epidemic.
    run_trial = rng -> begin
        s = simulate(model; n_initial = 10, rng)
        d = trial_data(s, design; end_of_follow_up = 100.0)
        count(d.event) < 300 && return nothing
        estimate_efficacy(CoxHazardRatio(), d)
    end
    oc = operating_characteristics(run_trial, 60; truth = 0.6, rng = StableRNG(4))
    @test oc.n_analysed >= 45
    @test abs(oc.bias) < 0.02
    @test oc.coverage >= 0.85
    @test oc.power == 1

    # Deferred vaccination of the control arm ends follow-up for both arms.
    deferred = IndividuallyRandomised(control_vaccination_time = 3.0)
    state = simulate(
        homogeneous_trial(deferred; efficacy = 0.6, mode = LeakyMode());
        n_initial = 10, rng = StableRNG(2)
    )
    data = trial_data(state, deferred; end_of_follow_up = 100.0)
    @test maximum(data.time) <= 3.0
end
