struct FirstTestOnly{T <: AbstractTestTiming} <: AbstractTestTiming
    timing::T
end

function InterventionStudies.illness_tests(
        t::FirstTestOnly, rng, person, illnesses, seeks_care, end_of_follow_up
    )
    tests = InterventionStudies.illness_tests(t.timing, rng, person, illnesses, seeks_care, end_of_follow_up)
    return isempty(tests) ? tests : [first(sort(tests; by = first))]
end

InterventionStudies.infection_start_column(t::FirstTestOnly) =
    InterventionStudies.infection_start_column(t.timing)
InterventionStudies.infection_end_column(t::FirstTestOnly) =
    InterventionStudies.infection_end_column(t.timing)
