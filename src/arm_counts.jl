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
and `"intervention"` are the same arm. Rows in neither arm are left out. `exclude`
names a column whose `true` rows are left out, such as the index cases that
started the outbreak; a `missing` value there keeps the row.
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
        label = Tables.getcolumn(row, arm)
        ismissing(label) && continue
        label = string(label)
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
    return _counts_at(_follow_up_rows(table, design; kwargs...), analysis_times)
end

# `cluster` and `eligible` name columns that follow-up does not read.
function _arm_counts(
        table, design::ClusterRandomised, analysis_times;
        cluster::Symbol = :cluster, eligible::Symbol = :eligible, kwargs...
    )
    return _counts_at(_follow_up_rows(table, design; kwargs...), analysis_times)
end

function _arm_counts(
        table, design::Union{RingTrial, SteppedWedge}, analysis_times;
        cluster::Symbol = :cluster, kwargs...
    )
    return _counts_at(_follow_up_rows(table, design; kwargs...), analysis_times)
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

function _arm_label(row, arm)
    label = Tables.getcolumn(row, arm)
    ismissing(label) && return nothing
    label = string(label)
    return label in ("intervention", "control") ? label : nothing
end

# A row is included from just after `start`; an event at `start` counts from there.
function _counts_at(rows, analysis_times)
    included = nextfloat.(rows.start)
    cases = max.(rows.event, included)
    function sorted(label)
        mine = rows.arm .== label
        return sort(included[mine]), sort(filter(isfinite, cases[mine]))
    end
    included_i, cases_i = sorted("intervention")
    included_c, cases_c = sorted("control")
    return map(analysis_times) do t
        ArmCounts(
            searchsortedlast(cases_i, t), searchsortedlast(included_i, t),
            searchsortedlast(cases_c, t), searchsortedlast(included_c, t)
        )
    end
end
