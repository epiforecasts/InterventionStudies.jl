"""
    CoxHazardRatio()

Efficacy as one minus the hazard ratio (vaccine over control) from a Cox
proportional hazards model with the arm as its only covariate, with a Wald
interval on the log scale. This recovers the efficacy of a leaky vaccine when
both arms face the same force of infection at each time, whether or not that
force changes over follow-up.
"""
struct CoxHazardRatio <: AbstractEstimator end

"""
    estimate_efficacy(::CoxHazardRatio, data; level = 0.95)

Estimate efficacy from trial data with the columns `arm`, `time` and `event`,
as [`trial_data`](@ref) returns them. Returns a named tuple
`(efficacy, lower, upper)`. All three are `NaN` when either arm has no cases.
"""
function estimate_efficacy(::CoxHazardRatio, data; level::Real = 0.95)
    columns = Tables.columntable(data)
    vaccine = [string(a) == "vaccine" for a in columns.arm]
    events = collect(Bool, columns.event)
    if !any(events .& vaccine) || !any(events .& .!vaccine)
        0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
        return (efficacy = NaN, lower = NaN, upper = NaN)
    end
    y = EventTime.(Float64.(columns.time), events)
    # Survival.jl stops on an absolute tolerance for the gradient of the log
    # partial likelihood, a sum over events, which rounding error keeps above
    # the default in large trials.
    tol = 1.0e-6 * count(events)
    model = fit(CoxModel, reshape(Float64.(vaccine), :, 1), y; tol)
    return _efficacy_interval(only(coef(model)), only(stderror(model)), level)
end
