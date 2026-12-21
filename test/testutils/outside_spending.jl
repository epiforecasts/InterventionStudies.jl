struct PowerSpending <: AbstractSpending
    rho::Float64
end
InterventionStudies.alpha_spent(s::PowerSpending, t, alpha) = alpha * t^s.rho
