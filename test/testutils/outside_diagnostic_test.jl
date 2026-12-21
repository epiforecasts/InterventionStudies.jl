# A diagnostic test written outside InterventionStudies, through its public
# interface only: illness with the infection under study is found with a
# sensitivity, and no other illness tests positive.
struct ImperfectTest <: AbstractDiagnosticTest
    sensitivity::Float64
end

InterventionStudies.tests_positive(t::ImperfectTest, rng, person, cause, time) =
    cause && rand(rng) < t.sensitivity
