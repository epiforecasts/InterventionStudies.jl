# A way of finding cases written outside InterventionStudies, through its
# public interface only: serology at the end of follow-up finds every
# infection, at one visit to each household.
struct EndOfFollowUpSerology <: AbstractCaseFinding end

InterventionStudies.find_case(::EndOfFollowUpSerology, rng, onset) =
    (case = !isnan(onset), visits = 0)
InterventionStudies.scheduled_visits(::EndOfFollowUpSerology) = 1
