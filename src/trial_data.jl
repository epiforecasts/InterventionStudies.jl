"""
    trial_data(table, design; arm = :arm, event_time = :event_time,
               count_from = 0.0, end_of_follow_up = Inf, exclude = nothing)

The analysis data of a trial: one row per participant, with the columns `arm`
(a string), `time` (time at risk from the start of follow-up) and `event`
(`true` for a case). For a [`ClusterRandomised`](@ref) design there are also
the columns `cluster` and `eligible`, read from the columns the keywords
`cluster` (by default the design's cluster attribute) and `eligible` name.

`table` has one row per person, in any form Tables.jl reads. `arm` names the
column holding each person's arm, and `event_time` the column with the time
of the event that counts as a case, `missing` or `NaN` for people without
one. Rows in neither arm `"intervention"` nor `"control"`, and rows whose `exclude`
column is `true`, are left out.

Follow-up starts `count_from` after the intervention arm receives the
intervention, so cases in the time it takes to protect are not counted. People with an event
before then are left out, as they were not at risk at the start of follow-up.
Follow-up ends at `end_of_follow_up` (on the same clock as the event times),
or when the control arm receives the intervention if that is earlier.
"""
function trial_data(table, design::IndividuallyRandomised; kwargs...)
    return _trial_data(table, design, NamedTuple(); kwargs...)
end

function trial_data(
        table, design::ClusterRandomised;
        cluster::Symbol = design.cluster, eligible::Symbol = :eligible, kwargs...
    )
    return _trial_data(table, design, (cluster = cluster, eligible = eligible); kwargs...)
end

function _trial_data(
        table, design, carried::NamedTuple; arm::Symbol = :arm,
        event_time::Symbol = :event_time, count_from::Real = 0.0,
        end_of_follow_up::Real = Inf, exclude::Union{Nothing, Symbol} = nothing
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    start = design.intervention_time + count_from
    stop = min(end_of_follow_up, design.control_intervention_time)
    stop > start ||
        throw(ArgumentError("follow-up must end after it starts"))
    isfinite(stop) ||
        throw(ArgumentError("follow-up needs a finite end_of_follow_up"))
    arms, times, events = String[], Float64[], Bool[]
    extra = map(_ -> Any[], carried)
    for row in Tables.rows(table)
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
        foreach((v, name) -> push!(v, Tables.getcolumn(row, name)), extra, carried)
    end
    return DataFrame(
        (; arm = arms, time = times, event = events, map(_narrow, extra)...)
    )
end

_narrow(v) = isempty(v) ? v : collect(mapreduce(typeof, promote_type, v), v)

"""
    trial_data(table, design::RingTrial; arm = :arm, event_time = :event_time,
               ring = design.ring, enrolment = design.enrolment,
               count_from = 10.0, count_until = Inf, exclude = nothing)

The analysis data of a ring trial: one row per ring member, with the columns
`arm`, `cluster` (the ring), `time` and `event`. Each ring is followed from
its own enrolment: a case counts if its event falls between `count_from` and
`count_until` after enrolment, and `time` is measured from `count_from` after
enrolment. Members with an event before that are left out. The window can
extend past the intervention in the delayed arm, because an intervention such
as a vaccine protects
only after a delay; Ebola ça Suffit counted cases from day 10 after
randomisation in both arms.
"""
function trial_data(
        table, design::RingTrial; arm::Symbol = :arm, event_time::Symbol = :event_time,
        ring::Symbol = design.ring, enrolment::Symbol = design.enrolment,
        count_from::Real = 10.0, count_until::Real = Inf,
        exclude::Union{Nothing, Symbol} = nothing
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    count_until > count_from ||
        throw(ArgumentError("count_until must be after count_from"))
    isfinite(count_until) ||
        throw(ArgumentError("follow-up needs a finite count_until"))
    arms, clusters, times, events = String[], Any[], Float64[], Bool[]
    for row in Tables.rows(table)
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        label = Tables.getcolumn(row, arm)
        ismissing(label) && continue
        label = string(label)
        label in ("intervention", "control") || continue
        start = Tables.getcolumn(row, enrolment) + count_from
        stop = Tables.getcolumn(row, enrolment) + count_until
        t = Tables.getcolumn(row, event_time)
        has_event = !ismissing(t) && !isnan(t)
        has_event && t < start && continue
        event = has_event && t <= stop
        push!(arms, label)
        push!(clusters, Tables.getcolumn(row, ring))
        push!(times, (event ? t : stop) - start)
        push!(events, event)
    end
    return DataFrame(arm = arms, cluster = _narrow(clusters), time = times, event = events)
end

"""
    trial_data(table, design::SteppedWedge; event_time = :event_time,
               crossover = :crossover_time, cluster = design.cluster,
               start = 0.0, count_from = 0.0, end_of_follow_up,
               exclude = nothing)

The analysis data of a stepped-wedge trial, on calendar time: up to two rows
per person, one for the time before their cluster crosses over (arm
`"control"`) and one from `count_from` after it (arm `"intervention"`), with the
columns `arm`, `cluster`, `entry` (when the row enters the risk set), `time`
(when it leaves) and `event`. Cases between crossover and `count_from` after it,
while the intervention takes effect, are counted in neither arm, and the person is
not followed further. `crossover` names the column of each person's crossover
time. Follow-up runs from `start` to `end_of_follow_up`. Analyse with
`CoxHazardRatio(entry = :entry, strata = :cluster)`.
"""
function trial_data(
        table, design::SteppedWedge; event_time::Symbol = :event_time,
        crossover::Symbol = :crossover_time, cluster::Symbol = design.cluster,
        start::Real = 0.0, count_from::Real = 0.0, end_of_follow_up::Real,
        exclude::Union{Nothing, Symbol} = nothing
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    end_of_follow_up > start ||
        throw(ArgumentError("end_of_follow_up must be after start"))
    arms, clusters, entries, times, events = String[], Any[], Float64[], Float64[], Bool[]
    function add!(label, c, from, to, t)
        to > from || return
        push!(arms, label)
        push!(clusters, c)
        push!(entries, from)
        push!(times, min(t, to))
        return push!(events, t <= to)
    end
    for row in Tables.rows(table)
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        t = Tables.getcolumn(row, event_time)
        t = ismissing(t) || isnan(t) ? Inf : t
        t <= start && continue
        c = Tables.getcolumn(row, cluster)
        switch = Tables.getcolumn(row, crossover)
        protected = switch + count_from
        add!("control", c, start, min(switch, end_of_follow_up), t)
        t > protected &&
            add!("intervention", c, max(start, protected), end_of_follow_up, t)
    end
    return DataFrame(
        arm = arms, cluster = _narrow(clusters), entry = entries, time = times, event = events
    )
end
