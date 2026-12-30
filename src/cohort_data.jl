"""
    cohort_data(table, tests; vaccinated = :vaccinated, start = 0.0, end_of_follow_up,
                exclude = nothing, columns = ())

The data of a cohort study whose cases are confirmed by a test: one row per
person in the population, with the columns `arm` (`"intervention"` for
vaccinated people, `"control"` for the others), `time` and `event`. A person
is a case when they have a positive test between `start` and `end_of_follow_up`. `time`
is the time from `start` to their first positive test, or to `end_of_follow_up` for
people without one. People with a positive test before `start` were not at
risk at the start of follow-up and are left out.

`table` has one row per person in the population, in any form Tables.jl
reads, and `vaccinated` names the column that is `true` for vaccinated
people. `tests` holds the tests of the study, with the columns `person` (the
row of the person in `table`), `time` and `test_positive`, as
[`test_negative_data`](@ref) returns them from the same table. Rows of
`table` whose `exclude` column is `true` are left out. `columns` names further
columns of `table` to keep.

[`AttackRateRatio`](@ref) estimates the risk of a positive test in
vaccinated against unvaccinated people from these data. [`CoxHazardRatio`](@ref)
estimates the ratio of hazards. A [`TestNegativeOddsRatio`](@ref) on the same
tests gives the estimate of the test-negative design, for comparison.
"""
function cohort_data(
        table, tests; vaccinated::Symbol = :vaccinated, start::Real = 0.0, end_of_follow_up::Real,
        exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    end_of_follow_up > start || throw(ArgumentError("end_of_follow_up must be after start"))
    kept = Symbol.(collect(columns))
    _check_columns(kept, (:arm, :time, :event))
    test_columns = Tables.columntable(tests)
    first_positive = Dict{Int, Float64}()
    for (person, t, positive) in zip(test_columns.person, test_columns.time, test_columns.test_positive)
        _yes_no(positive, :test_positive) && t <= end_of_follow_up || continue
        first_positive[person] = min(get(first_positive, person, Inf), Float64(t))
    end
    arms, times, events = String[], Float64[], Bool[]
    extra = [Any[] for _ in kept]
    for (i, row) in enumerate(Tables.rows(table))
        if exclude !== nothing && _excluded(row, exclude)
            continue
        end
        t = get(first_positive, i, Inf)
        t < start && continue
        event = isfinite(t)
        push!(arms, _yes_no(Tables.getcolumn(row, vaccinated), vaccinated) ? "intervention" : "control")
        push!(times, (event ? t : end_of_follow_up) - start)
        push!(events, event)
        foreach((v, name) -> push!(v, Tables.getcolumn(row, name)), extra, kept)
    end
    data = DataFrame(arm = arms, time = times, event = events)
    for (name, values) in zip(kept, extra)
        data[!, name] = _narrow(values)
    end
    return data
end
