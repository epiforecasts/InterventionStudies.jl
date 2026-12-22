"""
    check_analysis_data(table, design, analysis_times; kwargs...)

Check that the [`analysis_data`](@ref) method of `design` honours its keywords
on the study table `table`, and return `nothing`. It throws an `ArgumentError`
that names the first fault found. The checks are that:

- the data at each of `analysis_times` hold no follow-up after that time and no
  more cases than the data at a later time;
- `columns` keeps a column of `table` and gives the analysis data no column
  without it;
- for a design whose unit is `Clusters`, `cluster` names the column with the
  cluster of each person.

`table` must have a case after the earliest of `analysis_times`, or the first
check has nothing to find. `kwargs` are passed to `analysis_data`, as the
keywords of [`trial_data`](@ref) are, and `cluster` also names the column that
the third check replaces.
"""
function check_analysis_data(table, design::AbstractDesign, analysis_times::AbstractVector{<:Real}; kwargs...)
    times = sort(collect(analysis_times))
    isempty(times) && throw(ArgumentError("analysis_times must not be empty"))
    marker = :check_analysis_data_column
    checked = DataFrame(table)
    checked[!, marker] = 1:nrow(checked)
    full = analysis_data(checked, design; kwargs...)
    any(full.time .> first(times)) || throw(
        ArgumentError("the table has no follow-up after the earliest analysis time, so the check cannot show that it is honoured")
    )
    cases = Int[]
    for t in times
        data = analysis_data(checked, design; analysis_time = t, kwargs...)
        all(data.time .<= t) || throw(
            ArgumentError("the analysis data at analysis_time = $t hold follow-up after $t")
        )
        push!(cases, count(data.event))
    end
    issorted(cases) || throw(
        ArgumentError("the analysis data at an earlier analysis time hold more cases than at a later one")
    )
    kept = analysis_data(checked, design; columns = (marker,), kwargs...)
    (hasproperty(kept, marker) && !hasproperty(full, marker) && issubset(kept[!, marker], checked[!, marker])) ||
        throw(ArgumentError("columns does not keep the column it names"))
    if allocation_unit(design) isa Clusters
        name = get(NamedTuple(kwargs), :cluster, :cluster)
        alias = :check_analysis_data_cluster
        moved = copy(checked)
        moved[!, alias] = checked[!, name]
        moved[!, name] = fill(missing, nrow(moved))
        other = (; (k => v for (k, v) in pairs(kwargs) if k != :cluster)..., cluster = alias)
        moved_data = analysis_data(moved, design; other...)
        isequal(moved_data.cluster, full.cluster) ||
            throw(ArgumentError("cluster does not read the column it names"))
    end
    return nothing
end
