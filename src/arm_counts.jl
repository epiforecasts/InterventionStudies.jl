_yes_no(x::Bool, ::Symbol) = x
_yes_no(x::Real, name::Symbol) = x == 0 ? false : x == 1 ? true : _yes_no_error(x, name)
_yes_no(x, name::Symbol) = _yes_no_error(x, name)
_yes_no_error(x, name) = throw(
    ArgumentError("the column `$name` must hold true, false, 0 or 1, not $(repr(x))")
)

"""
    ArmCounts(cases_intervention, n_intervention, cases_control, n_control)

Cases and participants in the two arms of a study.
"""
struct ArmCounts
    cases_intervention::Int
    n_intervention::Int
    cases_control::Int
    n_control::Int
    function ArmCounts(cases_intervention, n_intervention, cases_control, n_control)
        0 <= cases_intervention <= n_intervention ||
            throw(ArgumentError("cases_intervention must be between 0 and n_intervention"))
        0 <= cases_control <= n_control ||
            throw(ArgumentError("cases_control must be between 0 and n_control"))
        return new(cases_intervention, n_intervention, cases_control, n_control)
    end
end

"""
    arm_counts(table; arm = :arm, outcome = :event, intervention = "intervention",
               control = "control", exclude = nothing)

Count cases and participants in each arm of a study table with one row per
person. `table` is any table that Tables.jl can read, such as a `DataFrame`.

`arm` names the column holding each person's arm, and `outcome` the column
that is `true` for a case. Arm values are compared as strings, so `:intervention`
and `"intervention"` are the same arm. Rows with a `missing` or `"not_enrolled"`
arm are left out, and any other label raises an `ArgumentError`. `exclude` names
a column whose `true` rows are left out, such as the index cases that started the
outbreak; a `missing` value there keeps the row.
"""
function arm_counts(
        table; arm::Symbol = :arm, outcome::Symbol = :event,
        intervention = "intervention", control = "control", exclude::Union{Nothing, Symbol} = nothing
    )
    intervention_label, control_label = string(intervention), string(control)
    counts = zeros(Int, 4)
    for row in Tables.rows(table)
        if exclude !== nothing && _excluded(row, exclude)
            continue
        end
        label = _arm_label(row, arm, (intervention_label, control_label))
        label === nothing && continue
        case = _yes_no(Tables.getcolumn(row, outcome), outcome)
        if label == intervention_label
            counts[1] += case
            counts[2] += 1
        elseif label == control_label
            counts[3] += case
            counts[4] += 1
        end
    end
    return ArmCounts(counts...)
end

"""
    arm_counts(source, design::AbstractDesign, analysis_times; event = :infection,
               columns = (), kwargs...)

The [`ArmCounts`](@ref) of the analysis data of [`trial_data`](@ref) at each of
`analysis_times`, with the keywords of `trial_data`. Cases and participants are
rows.
"""
function arm_counts(
        source, design::AbstractDesign, analysis_times::AbstractVector{<:Real};
        event::Symbol = :infection, columns = (), kwargs...
    )
    keep = isempty(columns) ? (;) : (; columns)
    Tables.istable(source) && return _arm_counts(source, design, analysis_times; keep..., kwargs...)
    table = _without_index(person_table(source, design; event, keep...))
    return _arm_counts(table, design, analysis_times; keep..., kwargs...)
end

function _arm_counts(table, design, analysis_times; kwargs...)
    return map(analysis_times) do t
        arm_counts(analysis_data(table, design; analysis_time = t, kwargs...))
    end
end

function _arm_counts(table, design::IndividuallyRandomised, analysis_times; kwargs...)
    return _individual_counts(table, design, analysis_times; kwargs...)
end

function _individual_counts(
        table, design, analysis_times; arm::Symbol = :arm,
        event_time::Symbol = :event_time, count_from::Real = 0.0,
        end_of_follow_up::Real = Inf, exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    _check_columns(columns, (:arm, :time, :event))
    start, stop = _follow_up(design, count_from, end_of_follow_up)
    keys = _CountKeys()
    for row in Tables.rows(table)
        _excluded(row, exclude) && continue
        label = _arm_label(row, arm)
        label === nothing && continue
        t = Tables.getcolumn(row, event_time)
        has_event = !ismissing(t) && !isnan(t)
        has_event && t < start && continue
        _push_keys!(keys, label, start, has_event && t <= stop ? t : Inf)
    end
    return _counts_at(keys, analysis_times)
end

function _arm_counts(
        table, design::ClusterRandomised, analysis_times;
        cluster::Symbol = :cluster, eligible::Symbol = :eligible, columns = (), kwargs...
    )
    _check_columns(columns, (:arm, :time, :event, :cluster, :eligible))
    return _individual_counts(table, design, analysis_times; kwargs...)
end

function _arm_counts(
        table, design::RingTrial, analysis_times; arm::Symbol = :arm,
        event_time::Symbol = :event_time, enrolment::Symbol = :enrolment_time,
        count_from::Real = 10.0, count_until::Real, cluster::Symbol = :cluster,
        exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    _check_columns(columns, (:arm, :cluster, :time, :event))
    count_until > count_from ||
        throw(ArgumentError("count_until must be after count_from"))
    isfinite(count_until) ||
        throw(ArgumentError("follow-up needs a finite count_until"))
    keys = _CountKeys()
    for row in Tables.rows(table)
        _excluded(row, exclude) && continue
        label = _arm_label(row, arm)
        label === nothing && continue
        enrolled = Tables.getcolumn(row, enrolment)
        start, stop = enrolled + count_from, enrolled + count_until
        stop > start || continue
        t = Tables.getcolumn(row, event_time)
        has_event = !ismissing(t) && !isnan(t)
        has_event && t < start && continue
        _push_keys!(keys, label, start, has_event && t <= stop ? t : Inf)
    end
    return _counts_at(keys, analysis_times)
end

function _arm_counts(
        table, design::SteppedWedge, analysis_times; event_time::Symbol = :event_time,
        crossover::Symbol = :intervention_time, cluster::Symbol = :cluster,
        start::Real = 0.0, count_from::Real = 0.0, end_of_follow_up::Real,
        exclude::Union{Nothing, Symbol} = nothing, columns = ()
    )
    count_from >= 0 || throw(ArgumentError("count_from must not be negative"))
    _check_columns(columns, (:arm, :cluster, :person, :crossover, :entry, :time, :event))
    end_of_follow_up > start ||
        throw(ArgumentError("end_of_follow_up must be after start"))
    keys = _CountKeys()
    for row in Tables.rows(table)
        _excluded(row, exclude) && continue
        t = Tables.getcolumn(row, event_time)
        t = ismissing(t) || isnan(t) ? Inf : t
        t <= start && continue
        switch = Tables.getcolumn(row, crossover)
        protected = switch + count_from
        control_end = min(switch, end_of_follow_up)
        control_end > start &&
            _push_keys!(keys, "control", start, t <= control_end ? t : Inf)
        from = max(start, protected)
        t > protected && end_of_follow_up > from &&
            _push_keys!(keys, "intervention", from, t <= end_of_follow_up ? t : Inf)
    end
    return _counts_at(keys, analysis_times)
end

# A missing value in the exclude column means the row is kept.
function _excluded(row, exclude)
    exclude === nothing && return false
    value = Tables.getcolumn(row, exclude)
    return !ismissing(value) && _yes_no(value, exclude)
end

function _intervention_rows(arms)
    labels = string.(arms)
    bad = unique(filter(a -> a != "intervention" && a != "control", labels))
    isempty(bad) || throw(
        ArgumentError(
            "arm must be \"intervention\" or \"control\", not " *
                join(repr.(bad), ", ")
        )
    )
    return labels .== "intervention"
end

function _data_counts(data)
    _intervention_rows(Tables.getcolumn(Tables.columntable(data), :arm))
    return arm_counts(data)
end

function _arm_label(row, arm, expected = ("intervention", "control"))
    return _checked_label(Tables.getcolumn(row, arm), expected)
end

function _checked_label(label, expected = ("intervention", "control"))
    ismissing(label) && return nothing
    label = string(label)
    label == "not_enrolled" && return nothing
    label in expected && return label
    throw(
        ArgumentError(
            "unexpected arm label " * repr(label) * "; expected " *
                join(repr.(expected), " or ") * ", \"not_enrolled\" or missing"
        )
    )
end

struct _CountKeys
    included::Dict{String, Vector{Float64}}
    cases::Dict{String, Vector{Float64}}
end

function _CountKeys()
    arms = ("intervention", "control")
    return _CountKeys(
        Dict(a => Float64[] for a in arms), Dict(a => Float64[] for a in arms)
    )
end

# A row is included from just after `start`; an event at `start` counts from there.
function _push_keys!(keys::_CountKeys, label, start, event_time)
    included = nextfloat(float(start))
    push!(keys.included[label], included)
    isfinite(event_time) && push!(keys.cases[label], max(float(event_time), included))
    return nothing
end

function _counts_at(keys::_CountKeys, analysis_times)
    foreach(sort!, values(keys.included))
    foreach(sort!, values(keys.cases))
    upto(v, t) = searchsortedlast(v, t)
    return map(analysis_times) do t
        ArmCounts(
            upto(keys.cases["intervention"], t), upto(keys.included["intervention"], t),
            upto(keys.cases["control"], t), upto(keys.included["control"], t)
        )
    end
end
