"""
    site_hazards(table; site, event_time = :event_time, exclude = nothing)

The daily hazard of infection at each site of a simulated population, from a
study table with one row per person (see [`person_table`](@ref)). `site` names
the column with the site of each person, such as a community. Returns a `Dict`
from each site to its daily hazards, as [`infection_hazard`](@ref) gives them
for the people at that site.
"""
function site_hazards(
        table; site::Symbol, event_time::Symbol = :event_time,
        exclude::Union{Nothing, Symbol} = nothing
    )
    columns = Tables.columntable(table)
    keep = exclude === nothing ? trues(length(columns[site])) :
        .!coalesce.(columns[exclude], false)
    sites = columns[site]
    return Dict(
        s => infection_hazard(
            (; event_time = columns[event_time][keep .& (sites .== s)])
        ) for s in unique(sites[keep])
    )
end
