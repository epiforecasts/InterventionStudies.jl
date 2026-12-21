struct EndOfFollowUpSerology <: AbstractCaseFinding end

InterventionStudies.find_case(::EndOfFollowUpSerology, rng, onset) =
    (case = !isnan(onset), visits = 0)
InterventionStudies.scheduled_visits(::EndOfFollowUpSerology) = 1
