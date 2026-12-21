# A spending function written outside InterventionStudies, through its public
# interface only: the type I error is spent in proportion to the information.
struct LinearSpending <: AbstractSpending end

InterventionStudies.alpha_spent(::LinearSpending, t, alpha) = alpha * t
