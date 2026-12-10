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

"""
    site_risk(hazard, start, follow_up)

The risk of infection from day `start` to day `start + follow_up - 1` for a
person uninfected at the start, `1 - exp(-H)` with `H` the sum of the daily
`hazard` over those days (no infection after the last day of `hazard`).
"""
function site_risk(hazard::AbstractVector{<:Real}, start::Integer, follow_up::Integer)
    start >= 0 || throw(ArgumentError("start must not be negative"))
    follow_up >= 1 || throw(ArgumentError("follow_up must be at least 1"))
    return -expm1(-sum(_hazard_on(hazard, d) for d in start:(start + follow_up - 1)))
end

"""
    rank_sites(scenarios, start, follow_up)

The sites ordered from the highest mean risk of infection over follow-up to
the lowest, with the mean taken over `scenarios`, a collection of `Dict`s
from site to daily hazards, such as [`site_hazards`](@ref) gives for each of
many simulated or forecast epidemics. Ranking on an ensemble of forecasts is
how Dean et al. (2020) propose choosing sites for a vaccine trial.
"""
function rank_sites(scenarios, start::Integer, follow_up::Integer)
    isempty(scenarios) && throw(ArgumentError("scenarios must not be empty"))
    sites = unique(Iterators.flatten(keys(s) for s in scenarios))
    mean_risk(site) = mean(
        haskey(s, site) ? site_risk(s[site], start, follow_up) : 0.0 for s in scenarios
    )
    return sort(sites; by = mean_risk, rev = true)
end
