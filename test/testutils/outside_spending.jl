struct LinearSpending <: AbstractSpending end

InterventionStudies.alpha_spent(::LinearSpending, t, alpha) = alpha * t
