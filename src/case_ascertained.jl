"""
    case_ascertained_data(rng, table; household = :household, arm = :arm,
                          event_time = :event_time, ascertainment = 1.0,
                          start = 0.0, stop = Inf, coprimary_window = 0.0,
                          follow_up, exclude = nothing, id = :id)

The data of a case-ascertained household study: households are recruited
through a case, and the other members are followed for secondary cases. The
result has one row per household contact, with the columns `arm`, `cluster`
(the household), `id`, `time` and `event`, for [`AttackRateRatio`](@ref) (one minus
the ratio of secondary attack rates) or
[`CoxHazardRatio`](@ref)`()`, with the robust standard error from
`cox_score_residuals(data; cluster = :cluster)`.

`table` has one row per person in the population, in any form Tables.jl
reads. `household` names the column with the household of each person,
`event_time` the time of illness (`missing` or `NaN` for none) and `arm` the
group each person is compared in: a `Bool`, such as whether they are
vaccinated (`true` for `"intervention"`), or a label `"intervention"` or
`"control"`. Contacts in neither group are left out. With `arm = nothing` the
study compares no groups, as when it estimates the secondary attack
proportion: every contact is kept and the result has no `arm` column.

The first case in a household is its index case. If it falls between
`start` and `stop`, it brings the household into the study with probability
`ascertainment`. Contacts ill within `coprimary_window` of the index case
were probably infected alongside it and are left out. The others are followed
from `coprimary_window` after the illness of the index case for `follow_up`,
and a contact ill in that time is a secondary case. Rows whose `exclude`
column is `true` are left out of the households.

The `id` of a contact is the value of the column of `table` named by `id`.
When `table` has no such column, it is the pair `(household, position)`, where
`position` counts the rows of that household in `table` in order, excluded rows
included. The pair stays the same for a contact as long as the rows of the
household in `table` stay the same. [`find_cases`](@ref) keys the draws of
each contact by it.

Whether a household is brought in is drawn from a generator of its own, seeded
from one number drawn from `rng` and the household. Two calls from copies of
the same `rng` then bring in the same households whatever changes in others.
"""
function case_ascertained_data(
        rng::AbstractRNG, table; household::Symbol = :household,
        arm::Union{Nothing, Symbol} = :arm,
        event_time::Symbol = :event_time, ascertainment::Real = 1.0, start::Real = 0.0,
        stop::Real = Inf, coprimary_window::Real = 0.0, follow_up::Real,
        exclude::Union{Nothing, Symbol} = nothing, id::Symbol = :id
    )
    0 <= ascertainment <= 1 ||
        throw(ArgumentError("ascertainment must be between 0 and 1"))
    coprimary_window >= 0 ||
        throw(ArgumentError("coprimary_window must not be negative"))
    follow_up > 0 || throw(ArgumentError("follow_up must be positive"))
    has_id = id in Tables.columnnames(Tables.columns(table))
    members = Dict{Any, Vector{Tuple{Float64, Any, Any}}}()
    # Positions count excluded rows too, so that excluding one person does not
    # change the key of the others.
    positions = Dict{Any, Int}()
    for row in Tables.rows(table)
        h = Tables.getcolumn(row, household)
        position = positions[h] = get(positions, h, 0) + 1
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        t = Tables.getcolumn(row, event_time)
        t = ismissing(t) ? NaN : Float64(t)
        push!(
            get!(() -> Tuple{Float64, Any, Any}[], members, h),
            (
                t, arm === nothing ? "control" : Tables.getcolumn(row, arm),
                has_id ? Tables.getcolumn(row, id) : (h, position),
            )
        )
    end
    arms, clusters, ids, times, events = String[], Any[], Any[], Float64[], Bool[]
    seed = _stream_seed(rng)
    for h in sort!(collect(keys(members)))
        people = members[h]
        ill = findall(p -> !isnan(first(p)), people)
        isempty(ill) && continue
        index = ill[argmin(first.(people[ill]))]
        onset = first(people[index])
        start <= onset <= stop || continue
        rand(_stream(seed, h, :ascertainment)) < ascertainment || continue
        from = onset + coprimary_window
        until = from + follow_up
        for (i, (t, group, key)) in enumerate(people)
            i == index && continue
            label = _group_label(group)
            label === nothing && continue
            !isnan(t) && t <= from && continue
            event = !isnan(t) && t <= until
            push!(arms, label)
            push!(clusters, h)
            push!(ids, key)
            push!(times, (event ? t : until) - from)
            push!(events, event)
        end
    end
    data = DataFrame(
        arm = arms, cluster = _narrow(clusters), id = _narrow(ids), time = times,
        event = events
    )
    return arm === nothing ? data[:, [:cluster, :id, :time, :event]] : data
end

_group_label(group::Bool) = group ? "intervention" : "control"
_group_label(::Missing) = nothing
function _group_label(group)
    label = string(group)
    return label in ("intervention", "control") ? label : nothing
end
