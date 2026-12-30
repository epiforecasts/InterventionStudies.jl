# The interface for writing a design, a simulator adapter or a fit outside the
# package: public, but called qualified (`InterventionStudies.assign`) so that
# `using InterventionStudies` does not bring these generic names into scope.
public allocation_unit, assign, receives_intervention, analysis_data,
    other_illness_times, other_illness_episodes, illness_tests, tests_positive, infection_start_column, infection_end_column, log_ratio_se, find_case, scheduled_visits,
    alpha_spent, score_bounds, conclusion, maximum_size, allocation_probability, arm_posterior,
    loglikelihood_gradient!, IntervalCoxLikelihood, CoxFrailtyLikelihood
