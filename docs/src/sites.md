# Choosing trial sites

[`site_hazards`](@ref) turns a table with one row per person into the daily hazard of infection at each site. The risk over a trial window and the ranking of sites are a few lines on top of it, so they are written here as a script.

The example below uses three sites and five simulated epidemics. Each epidemic is a table with the site and infection time of 2000 people at each site, with `missing` for people never infected. In practice each table comes from a simulator, through [`person_table`](@ref), or from a forecast.

```@example sites
using InterventionStudies, DataFrames, Distributions, StableRNGs, Statistics

function epidemic(rng; rates = (a = 0.002, b = 0.01, c = 0.005), n = 2000, horizon = 120)
    rows = [
        (; site, event_time = (t = rand(rng, Exponential(1 / rate)); t <= horizon ? t : missing))
            for (site, rate) in pairs(rates) for _ in 1:n
    ]
    return DataFrame(rows)
end

rng = StableRNG(1)
scenarios = [site_hazards(epidemic(rng); site = :site) for _ in 1:5]
first(scenarios)[:b][1:5]
```

Element `d + 1` of each vector is the hazard on day `d`. A person uninfected at day `start` is infected by the end of day `start + follow_up - 1` with probability `1 - exp(-H)`, where `H` is the sum of the daily hazards over those days. Days after the last element of the vector have no hazard.

```@example sites
function site_risk(hazard, start, follow_up)
    days = start:(start + follow_up - 1)
    return -expm1(-sum(d < length(hazard) ? hazard[d + 1] : 0.0 for d in days))
end

start, follow_up = 30, 60
sites = unique(Iterators.flatten(keys.(scenarios)))
mean_risk = Dict(
    site => mean(haskey(s, site) ? site_risk(s[site], start, follow_up) : 0.0 for s in scenarios)
        for site in sites
)
sort(collect(mean_risk); by = last, rev = true)
```

A site absent from a scenario, because nobody there was left after exclusions, counts as zero risk in that scenario. Averaging the risk over many scenarios, simulated or forecast, and enrolling at the sites with the highest mean is one way to choose sites for a trial of a vaccine.
