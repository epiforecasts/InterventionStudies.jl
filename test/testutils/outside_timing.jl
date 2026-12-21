# A test timing written outside InterventionStudies that wraps another one:
# only the first test of the wrapped timing is taken. It forwards the columns
# the wrapped timing reads.
struct FirstTestOnly{T <: AbstractTestTiming} <: AbstractTestTiming
    timing::T
end

function InterventionStudies.illness_tests(
        t::FirstTestOnly, rng, person, illnesses, seeks_care, stop
    )
    tests = InterventionStudies.illness_tests(t.timing, rng, person, illnesses, seeks_care, stop)
    return isempty(tests) ? tests : [first(sort(tests; by = first))]
end

InterventionStudies.infection_start_column(t::FirstTestOnly) =
    InterventionStudies.infection_start_column(t.timing)
InterventionStudies.infection_end_column(t::FirstTestOnly) =
    InterventionStudies.infection_end_column(t.timing)
