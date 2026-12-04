"""
    ArmCounts(cases_treated, n_treated, cases_control, n_control)

Cases and participants in the two arms of a study.
"""
struct ArmCounts
    cases_treated::Int
    n_treated::Int
    cases_control::Int
    n_control::Int
    function ArmCounts(cases_treated, n_treated, cases_control, n_control)
        0 <= cases_treated <= n_treated ||
            throw(ArgumentError("cases_treated must be between 0 and n_treated"))
        0 <= cases_control <= n_control ||
            throw(ArgumentError("cases_control must be between 0 and n_control"))
        return new(cases_treated, n_treated, cases_control, n_control)
    end
end

"""
    arm_counts(table; arm = :arm, outcome = :infected, treated = "vaccine",
               control = "control", exclude = nothing)

Count cases and participants in each arm of a study table with one row per
person. `table` is any table that Tables.jl can read, such as a `DataFrame`.

`arm` names the column holding each person's arm, and `outcome` the column
that is `true` for a case. Arm values are compared as strings, so `:vaccine`
and `"vaccine"` are the same arm. Rows in neither arm are left out. `exclude`
names a column whose `true` rows are left out, such as the index cases that
started the outbreak; a `missing` value there keeps the row.
"""
function arm_counts(
        table; arm::Symbol = :arm, outcome::Symbol = :infected,
        treated = "vaccine", control = "control", exclude::Union{Nothing, Symbol} = nothing
    )
    treated_label, control_label = string(treated), string(control)
    counts = zeros(Int, 4)
    for row in Tables.rows(table)
        if exclude !== nothing && coalesce(Tables.getcolumn(row, exclude), false)
            continue
        end
        label = Tables.getcolumn(row, arm)
        ismissing(label) && continue
        label = string(label)
        case = Tables.getcolumn(row, outcome) === true
        if label == treated_label
            counts[1] += case
            counts[2] += 1
        elseif label == control_label
            counts[3] += case
            counts[4] += 1
        end
    end
    return ArmCounts(counts...)
end
