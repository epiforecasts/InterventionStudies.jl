struct ImperfectTest <: AbstractDiagnosticTest
    sensitivity::Float64
end

InterventionStudies.tests_positive(t::ImperfectTest, rng, person, cause, time) =
    cause && rand(rng) < t.sensitivity

InterventionStudies.infection_start_column(::ImperfectTest) = nothing
InterventionStudies.infection_end_column(::ImperfectTest) = nothing
