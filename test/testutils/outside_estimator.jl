struct SmoothedRiskRatio <: AbstractEstimator end

function InterventionStudies.log_ratio_se(::SmoothedRiskRatio, data)
    c = arm_counts(data; outcome = :event)
    a, b = c.cases_intervention + 0.5, c.cases_control + 0.5
    n1, n0 = c.n_intervention + 1, c.n_control + 1
    return (log(a / n1) - log(b / n0), sqrt(1 / a - 1 / n1 + 1 / b - 1 / n0))
end

function InterventionStudies.estimate_effect(est::SmoothedRiskRatio, data; level = 0.95)
    log_ratio, se = InterventionStudies.log_ratio_se(est, data)
    z = quantile(Normal(), 1 - (1 - level) / 2)
    return (
        effect = 1 - exp(log_ratio), lower = 1 - exp(log_ratio + z * se),
        upper = 1 - exp(log_ratio - z * se),
    )
end
