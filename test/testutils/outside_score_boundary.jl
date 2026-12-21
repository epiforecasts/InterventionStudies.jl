struct ConstantZBoundary <: AbstractScoreBoundary
    critical::Float64
end

InterventionStudies.score_bounds(b::ConstantZBoundary, v) =
    (-b.critical * sqrt(v), b.critical * sqrt(v))
