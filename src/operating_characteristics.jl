"""
    operating_characteristics(rng, trial, n_sim; truth)
    operating_characteristics(trial, n_sim; truth, rng = Random.default_rng())

Bias, root mean squared error, coverage and power of an analysis over
`n_sim` simulated trials.

`trial(rng)` simulates one trial and returns its estimate as a named tuple
`(effect, lower, upper)`, as [`estimate_effect`](@ref) does, or `nothing`
for a trial that is not analysed, such as one in which the outbreak died out.
`truth` is the effect the analysis should recover.

Returns a named tuple with `n_analysed`, `bias` and `rmse` of the estimate,
`coverage` (the share of intervals that contain `truth`) and `power` (the share
of intervals with a lower bound above zero). Bias and error are over the
trials with a finite estimate; an interval that is `NaN` counts as neither
covering `truth` nor showing an effect.
"""
function operating_characteristics(
        trial, n_sim::Integer; truth::Real, rng::AbstractRNG = Random.default_rng()
    )
    return operating_characteristics(rng, trial, n_sim; truth)
end

function operating_characteristics(rng::AbstractRNG, trial, n_sim::Integer; truth::Real)
    n_sim > 0 || throw(ArgumentError("n_sim must be positive"))
    estimates = [trial(rng) for _ in 1:n_sim]
    analysed = filter(!isnothing, estimates)
    n = length(analysed)
    finite = filter(isfinite, [e.effect for e in analysed])
    error = finite .- truth
    covered = count(e -> e.lower <= truth <= e.upper, analysed)
    detected = count(e -> e.lower > 0, analysed)
    return (
        n_analysed = n,
        bias = isempty(error) ? NaN : mean(error),
        rmse = isempty(error) ? NaN : sqrt(mean(abs2, error)),
        coverage = n == 0 ? NaN : covered / n,
        power = n == 0 ? NaN : detected / n,
    )
end
