# A score boundary written outside InterventionStudies, through its public
# interface only: a two-sided test at the same critical value of the
# z-statistic at each look.
struct ConstantZBoundary <: AbstractScoreBoundary
    critical::Float64
end

InterventionStudies.score_bounds(b::ConstantZBoundary, v) =
    (-b.critical * sqrt(v), b.critical * sqrt(v))
