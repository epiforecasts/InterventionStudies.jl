"""
    trial_data(source, design::AbstractDesign; event = :infection, columns = (), kwargs...)

The analysis data of a study of `design`. `source` is either a study table in
any form Tables.jl reads, with one row per person and the columns listed under
[`person_table`](@ref), or a simulation from a simulator that defines
`person_table`. From a simulation the cases that started the outbreak are left
out, and `event` (default `:infection`) names the event that counts as a case.
For a table, give the column with the event time by `event_time` instead: `event`
raises an `ArgumentError`, and so does a table with `true` values in an `index`
column unless `exclude` is set, for example to `:index`. `columns` names further
columns to keep, read from the table or, for a simulation, from the table
`person_table` builds with these columns added. The other keywords and the columns returned are
those of the [`analysis_data`](@ref) method of the design.
"""
function trial_data(
        source, design::AbstractDesign; event::Union{Nothing, Symbol} = nothing, columns = (), kwargs...
    )
    # Designs and simulators written outside the package need not take `columns`.
    keep = isempty(columns) ? (;) : (; columns)
    if Tables.istable(source)
        _check_study_table(source, event, get(kwargs, :exclude, nothing))
        return analysis_data(source, design; keep..., kwargs...)
    end
    event = something(event, :infection)
    table = _without_index(person_table(source, design; event, keep...))
    return analysis_data(table, design; keep..., kwargs...)
end

# A study table has its event in a column, chosen by `event_time`, and its index
# cases are left out by `exclude`; neither is done for it unless asked.
function _check_study_table(table, event, exclude)
    event === nothing ||
        throw(ArgumentError("event applies to simulations only; for a table, name the column with the event time by event_time"))
    if exclude === nothing && :index in Tables.columnnames(table) &&
            any(x -> coalesce(x, false) === true, Tables.getcolumn(table, :index))
        throw(ArgumentError("the table has index cases; leave them out with exclude = :index"))
    end
    return nothing
end

function _without_index(table)
    columns = Tables.columntable(table)
    keep = .!coalesce.(Tables.getcolumn(columns, :index), false)
    return map(column -> column[keep], columns)
end

"""
    analysis_data(table, design; kwargs...)

The analysis data of a study of `design` from its study table, which has no
index cases. Every design defines a method, called by [`trial_data`](@ref),
[`arm_counts`](@ref), [`group_sequential`](@ref) and
[`permutation_test`](@ref). Every method must honour these keywords, and one
that takes `kwargs...` must act on them or pass them on:

- `columns`: names of further columns of `table` to keep;
- `analysis_time`: an interim analysis sees only the events up to this time, and follow-up ends there.

A method for a design used with `permutation_test` must also honour `cluster`,
the name of the column with the cluster of each person. `permutation_test` does
not run on `IndividuallyRandomised` because it has no cluster column.
"""
function analysis_data end

"""
    analysis_data(table, design; arm = :arm, event_time = :event_time,
               count_from = 0.0, end_of_follow_up = Inf, analysis_time = Inf,
               exclude = nothing, columns = ())

The analysis data of a trial, with one row per participant and the columns
`arm` (a string), `time` (time at risk from the start of follow-up) and
`event` (`true` for a case). For a [`ClusterRandomised`](@ref) design the
columns `cluster` and `eligible` are added, read from the columns named by the
keywords `cluster` and `eligible`. `columns` names further columns of `table`
to keep, such as the community of each participant for an analysis
stratified by community.

`table` is a study table in any form Tables.jl reads (see
[`person_table`](@ref)). The keyword `arm` names the column with the arm of
each person, and `event_time` the column with the time of the event that
counts as a case, `missing` or `NaN` for people without one. Rows in neither
the `"intervention"` nor the `"control"` arm are left out, and so are rows
whose `exclude` column is `true`.

Follow-up starts `count_from` after the intervention arm receives the
intervention, so that cases occurring before the intervention protects are not
counted. People with an event before then were not at risk at the start of
follow-up and are left out. Follow-up ends at `end_of_follow_up`, on the same
clock as the event times, or when the control arm receives the intervention,
whichever is earlier. An interim analysis at `analysis_time` sees only the
events up to then, and follow-up ends there too.
"""
function analysis_data(table, design::IndividuallyRandomised; kwargs...)
    return _trial_data(table, design, NamedTuple(); kwargs...)
end

function analysis_data(
        table, design::ClusterRandomised;
        cluster::Symbol = :cluster, eligible::Symbol = :eligible, kwargs...
    )
    return _trial_data(table, design, (cluster = cluster, eligible = eligible); kwargs...)
end

function _trial_data(
        table, design, extra_columns::NamedTuple; arm::Symbol = :arm,
        event_time::Symbol = :event_time, count_from::Real = 0.0,
        end_of_follow_up::Real = Inf, analysis_time::Real = Inf,
        exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    _check_columns(columns, (:arm, :time, :event, keys(extra_columns)...))
    extra_columns = merge(extra_columns, NamedTuple{Tuple(columns)}(Tuple(columns)))
    start, stop = _follow_up(design, count_from, end_of_follow_up)
    stop = min(stop, analysis_time)
    arms, times, events = String[], Float64[], Bool[]
    extra = map(_ -> Any[], extra_columns)
    for row in (stop > start ? Tables.rows(table) : ())
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        label = Tables.getcolumn(row, arm)
        ismissing(label) && continue
        label = string(label)
        label in ("intervention", "control") || continue
        t = Tables.getcolumn(row, event_time)
        has_event = !ismissing(t) && !isnan(t)
        has_event && t < start && continue
        event = has_event && t <= stop
        push!(arms, label)
        push!(times, (event ? t : stop) - start)
        push!(events, event)
        foreach((v, name) -> push!(v, Tables.getcolumn(row, name)), extra, extra_columns)
    end
    return DataFrame(
        (; arm = arms, time = times, event = events, map(_narrow, extra)...)
    )
end

function _follow_up(design, count_from, end_of_follow_up)
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    start = design.intervention_time + count_from
    stop = min(end_of_follow_up, design.control_intervention_time)
    stop > start ||
        throw(ArgumentError("follow-up must end after it starts"))
    isfinite(stop) ||
        throw(ArgumentError("follow-up needs a finite end_of_follow_up"))
    return start, stop
end

_narrow(v) = isempty(v) ? v : collect(mapreduce(typeof, promote_type, v), v)

# Further columns are added to the analysis data by name, so one that names a
# column the analysis data compute would silently replace it.
function _check_columns(columns, computed)
    for name in columns
        name in computed &&
            throw(ArgumentError("columns must not name the column $name of the analysis data"))
    end
    return nothing
end

"""
    analysis_data(table, design::RingTrial; arm = :arm, event_time = :event_time,
               cluster = :cluster, enrolment = :enrolment_time,
               count_from = 10.0, count_until, analysis_time = Inf,
               exclude = nothing, columns = ())

The analysis data of a ring trial, with one row per ring member and the
columns `arm`, `cluster` (the ring), `time` and `event`. Each ring is followed
from its own enrolment. A case counts if its event falls between `count_from`
and `count_until` after enrolment, and `time` is measured from `count_from`
after enrolment. Members with an event before then are left out. The keywords
`cluster` and `enrolment` name the columns with the ring of each member and its
enrolment time. An interim analysis at `analysis_time` sees only the events up
to then: rings are followed until then at most, and rings whose follow-up has
not started by then are left out. `columns` names further columns of `table`
to keep.

The counting window can extend past the time the delayed arm receives the
intervention, because a vaccine, for example, protects only after a delay.
Ebola ça Suffit counted cases from day 10 after randomisation in both arms.
"""
function analysis_data(
        table, design::RingTrial; arm::Symbol = :arm, event_time::Symbol = :event_time,
        cluster::Symbol = :cluster, enrolment::Symbol = :enrolment_time,
        count_from::Real = 10.0, count_until::Real, analysis_time::Real = Inf,
        exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    _check_columns(columns, (:arm, :cluster, :time, :event))
    count_until > count_from ||
        throw(ArgumentError("count_until must be after count_from"))
    isfinite(count_until) ||
        throw(ArgumentError("follow-up needs a finite count_until"))
    arms, clusters, times, events = String[], Any[], Float64[], Bool[]
    extra = map(_ -> Any[], NamedTuple{Tuple(columns)}(Tuple(columns)))
    for row in Tables.rows(table)
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        label = Tables.getcolumn(row, arm)
        ismissing(label) && continue
        label = string(label)
        label in ("intervention", "control") || continue
        start = Tables.getcolumn(row, enrolment) + count_from
        stop = min(Tables.getcolumn(row, enrolment) + count_until, analysis_time)
        stop > start || continue
        t = Tables.getcolumn(row, event_time)
        has_event = !ismissing(t) && !isnan(t)
        has_event && t < start && continue
        event = has_event && t <= stop
        push!(arms, label)
        push!(clusters, Tables.getcolumn(row, cluster))
        push!(times, (event ? t : stop) - start)
        push!(events, event)
        foreach(name -> push!(extra[name], Tables.getcolumn(row, name)), columns)
    end
    return DataFrame(
        (; arm = arms, cluster = _narrow(clusters), time = times, event = events, map(_narrow, extra)...)
    )
end

"""
    analysis_data(table, design::SteppedWedge; event_time = :event_time,
               crossover = :intervention_time, cluster = :cluster,
               start = 0.0, count_from = 0.0, end_of_follow_up,
               analysis_time = Inf, exclude = nothing, columns = ())

The analysis data of a stepped-wedge trial on calendar time, with up to two
rows per person: one for the time before their cluster crosses over (arm
`"control"`) and one from `count_from` after crossover (arm
`"intervention"`). The columns are `arm`, `cluster`, `person` (the position of
the person in `table`, shared by their rows), `crossover` (the crossover time
of the person), `entry` (when the row enters the risk set), `time` (when it
leaves) and `event`. A case between
crossover and `count_from` after it, while the intervention takes effect,
counts in neither arm, and the person is not followed further. The keywords
`crossover` and `cluster` name the columns with the crossover time and the
cluster of each person. Follow-up runs from `start` to `end_of_follow_up`, or
to `analysis_time` for an interim analysis. `columns` names further columns of
`table` to keep, repeated on both rows of a person.
Analyse the data with `CoxHazardRatio(entry = :entry)`, which compares
clusters that have crossed over with clusters that have not at the same
calendar time. Strata by cluster leave nothing to compare: at any time,
everyone at risk in a cluster is in the same arm.
"""
function analysis_data(
        table, design::SteppedWedge; event_time::Symbol = :event_time,
        crossover::Symbol = :intervention_time, cluster::Symbol = :cluster,
        start::Real = 0.0, count_from::Real = 0.0, end_of_follow_up::Real,
        analysis_time::Real = Inf, exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    _check_columns(columns, (:arm, :cluster, :person, :crossover, :entry, :time, :event))
    end_of_follow_up > start ||
        throw(ArgumentError("end_of_follow_up must be after start"))
    end_of_follow_up = min(end_of_follow_up, analysis_time)
    arms, clusters, entries, times, events = String[], Any[], Float64[], Float64[], Bool[]
    people, crossovers = Int[], Float64[]
    extra = map(_ -> Any[], NamedTuple{Tuple(columns)}(Tuple(columns)))
    function add!(label, c, from, to, t, row, person, switch)
        to > from || return
        push!(people, person)
        push!(crossovers, switch)
        foreach(name -> push!(extra[name], Tables.getcolumn(row, name)), columns)
        push!(arms, label)
        push!(clusters, c)
        push!(entries, from)
        push!(times, min(t, to))
        return push!(events, t <= to)
    end
    for (person, row) in enumerate(Tables.rows(table))
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        t = Tables.getcolumn(row, event_time)
        t = ismissing(t) || isnan(t) ? Inf : t
        t <= start && continue
        c = Tables.getcolumn(row, cluster)
        switch = Tables.getcolumn(row, crossover)
        protected = switch + count_from
        add!("control", c, start, min(switch, end_of_follow_up), t, row, person, switch)
        t > protected &&
            add!("intervention", c, max(start, protected), end_of_follow_up, t, row, person, switch)
    end
    return DataFrame(
        (;
            arm = arms, cluster = _narrow(clusters), person = people, crossover = crossovers,
            entry = entries, time = times, event = events, map(_narrow, extra)...,
        )
    )
end
