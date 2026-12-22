"""
    trial_data(source, design::AbstractDesign; event = :infection, columns = (), kwargs...)

The analysis data of a study of `design`. `source` is either a study table in
any form Tables.jl reads, with one row per person and the columns listed under
[`person_table`](@ref), or a simulation from a simulator that defines
`person_table`. From a simulation the cases that started the outbreak are left
out, and `event` names the event that counts as a case. `columns` names further
columns to keep, read from the table or, for a simulation, from the table
`person_table` builds with these columns added. The other keywords and the columns returned are
those of the [`analysis_data`](@ref) method of the design.
"""
function trial_data(
        source, design::AbstractDesign; event::Symbol = :infection, columns = (), kwargs...
    )
    # Designs and simulators written outside the package need not take `columns`.
    keep = isempty(columns) ? (;) : (; columns)
    Tables.istable(source) && return analysis_data(source, design; keep..., kwargs...)
    table = _without_index(person_table(source, design; event, keep...))
    return analysis_data(table, design; keep..., kwargs...)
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
not run on `IndividuallyRandomised` or `RingTrial` because they have no cluster
column.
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
    follow_up = _follow_up_rows(
        table, design; arm, event_time, count_from, end_of_follow_up, exclude, columns
    )
    seen = _until(follow_up, analysis_time)
    extra = merge(extra_columns, NamedTuple{Tuple(columns)}(Tuple(columns)))
    return DataFrame(
        (;
            arm = seen.arm, time = seen.time .- seen.start, event = seen.event,
            _read_columns(table, seen.row, extra)...,
        )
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

# The rules of follow-up, written once for each design: one entry for each
# person (two for a person in a stepped-wedge trial) with the row of `table`, the
# arm, the start and end of follow-up and the time of the event (`Inf` if there is
# none within follow-up). `analysis_data` and `arm_counts` both read them.
function _follow_up_rows end

function _follow_up_rows(table, design::IndividuallyRandomised; kwargs...)
    return _individual_rows(table, design, (:arm, :time, :event); kwargs...)
end

function _follow_up_rows(table, design::ClusterRandomised; kwargs...)
    return _individual_rows(table, design, (:arm, :time, :event, :cluster, :eligible); kwargs...)
end

function _individual_rows(
        table, design, reserved; arm::Symbol = :arm, event_time::Symbol = :event_time,
        count_from::Real = 0.0, end_of_follow_up::Real = Inf,
        exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    _check_columns(columns, reserved)
    start, stop = _follow_up(design, count_from, end_of_follow_up)
    rows = _FollowUpRows()
    for (i, row) in enumerate(Tables.rows(table))
        _excluded(row, exclude) && continue
        label = _arm_label(row, arm)
        label === nothing && continue
        t = _event_time(row, event_time)
        t < start && continue
        _push_row!(rows, i, label, start, stop, t)
    end
    return rows
end

function _follow_up_rows(
        table, design::RingTrial; arm::Symbol = :arm, event_time::Symbol = :event_time,
        enrolment::Symbol = :enrolment_time, count_from::Real = 10.0, count_until::Real,
        exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    _check_columns(columns, (:arm, :cluster, :time, :event))
    count_until > count_from ||
        throw(ArgumentError("count_until must be after count_from"))
    isfinite(count_until) ||
        throw(ArgumentError("follow-up needs a finite count_until"))
    rows = _FollowUpRows()
    for (i, row) in enumerate(Tables.rows(table))
        _excluded(row, exclude) && continue
        label = _arm_label(row, arm)
        label === nothing && continue
        enrolled = Tables.getcolumn(row, enrolment)
        start, stop = enrolled + count_from, enrolled + count_until
        t = _event_time(row, event_time)
        t < start && continue
        _push_row!(rows, i, label, start, stop, t)
    end
    return rows
end

function _follow_up_rows(
        table, design::SteppedWedge; event_time::Symbol = :event_time,
        crossover::Symbol = :intervention_time, start::Real = 0.0, count_from::Real = 0.0,
        end_of_follow_up::Real, exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    _check_columns(columns, (:arm, :cluster, :person, :crossover, :entry, :time, :event))
    end_of_follow_up > start ||
        throw(ArgumentError("end_of_follow_up must be after start"))
    rows = _FollowUpRows()
    for (i, row) in enumerate(Tables.rows(table))
        _excluded(row, exclude) && continue
        t = _event_time(row, event_time)
        t <= start && continue
        switch = Tables.getcolumn(row, crossover)
        protected = switch + count_from
        control_end = min(switch, end_of_follow_up)
        control_end > start && _push_row!(rows, i, "control", start, control_end, t)
        from = max(start, protected)
        t > protected && end_of_follow_up > from &&
            _push_row!(rows, i, "intervention", from, end_of_follow_up, t)
    end
    return rows
end

_FollowUpRows() = (; row = Int[], arm = String[], start = Float64[], stop = Float64[], event = Float64[])

function _push_row!(rows, i, label, start, stop, t)
    push!(rows.row, i)
    push!(rows.arm, label)
    push!(rows.start, start)
    push!(rows.stop, stop)
    push!(rows.event, t <= stop ? t : Inf)
    return nothing
end

_event_time(row, name) = (t = Tables.getcolumn(row, name); ismissing(t) || isnan(t) ? Inf : t)

# The follow-up that an analysis at `analysis_time` sees: it ends there at the
# latest, and an entry that has not started by then is left out.
function _until(rows, analysis_time)
    stop = min.(rows.stop, analysis_time)
    keep = stop .> rows.start
    event_time = rows.event[keep]
    stop = stop[keep]
    event = event_time .<= stop
    return (
        row = rows.row[keep], arm = rows.arm[keep], start = rows.start[keep],
        event_time, event, time = ifelse.(event, event_time, stop),
    )
end

# Indexing the columns keeps their element types.
function _read_columns(table, rows, names::NamedTuple)
    columns = Tables.columns(table)
    return map(name -> Tables.getcolumn(columns, name)[rows], names)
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
    follow_up = _follow_up_rows(
        table, design; arm, event_time, enrolment, count_from, count_until, exclude, columns
    )
    seen = _until(follow_up, analysis_time)
    return DataFrame(
        (;
            arm = seen.arm, _read_columns(table, seen.row, (; cluster))...,
            time = seen.time .- seen.start, event = seen.event,
            _read_columns(table, seen.row, NamedTuple{Tuple(columns)}(Tuple(columns)))...,
        )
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
    follow_up = _follow_up_rows(
        table, design; event_time, crossover, start, count_from, end_of_follow_up, exclude, columns
    )
    seen = _until(follow_up, analysis_time)
    return DataFrame(
        (;
            arm = seen.arm, _read_columns(table, seen.row, (; cluster))...,
            person = seen.row,
            crossover = Float64.(_read_columns(table, seen.row, (; crossover)).crossover),
            entry = seen.start, time = seen.time, event = seen.event,
            _read_columns(table, seen.row, NamedTuple{Tuple(columns)}(Tuple(columns)))...,
        )
    )
end
