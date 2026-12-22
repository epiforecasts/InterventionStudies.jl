"""
Estimation of the effects of interventions against infectious diseases from
trials and observational studies in simulated outbreaks.

Analyses work on a study table with one row per person in the population,
from any model that can write one.
"""
module InterventionStudies

using DataFrames: DataFrame, nrow
using LinearAlgebra: dot
using SpecialFunctions: logbeta, loggamma
using Distributions: Beta, Binomial, Gamma, Normal, Poisson, TDist, UnivariateDistribution, cdf, ccdf, pdf, quantile
using Random: Random, AbstractRNG, Xoshiro, randexp, randperm, shuffle
using Statistics: mean, var
using Tables: Tables

export AbstractDesign, IndividuallyRandomised, ClusterRandomised, RingTrial, SteppedWedge, AllocatedClusters, crossover_time
export AbstractUnit, Individuals, Clusters, Rings
export add_design, person_table, trial_data
export ArmCounts, arm_counts
export AbstractEstimator, AttackRateRatio, ScoreAttackRateRatio, CumulativeHazardRatio, IncidenceRateRatio, CoxHazardRatio, cox_loglikelihood, cox_score_residuals
export interval_cox_loglikelihood, IntervalCoxLikelihood, serology_data
export InverseVarianceMeta
export cox_frailty_loglikelihood, CoxFrailtyLikelihood, log_normal_frailty_logpdf, gamma_frailty_logpdf
export ClusterRiskRatio, DesignEffectAttackRateRatio, TestNegativeOddsRatio, MantelHaenszelOddsRatio, test_negative_data, cohort_data, sample_participants, match_test_negatives, one_test_per_person, case_ascertained_data
export AbstractCaseFinding, SymptomReports, HomeVisits, TriggeredVisits, find_cases
export affordable_households, study_cost
export AbstractOtherIllness, RecurrentIllness, ImmunisingIllness, EpisodicIllness
export AbstractTestTiming, TestAtOnset, DailyTesting, AbstractDiagnosticTest, CauseOfIllness, InfectionAtTest
export conditional_loglikelihood
export estimate_effect, operating_characteristics
export AbstractAllocationRule, FixedAllocation, RSIHRAllocation, NeymanAllocation,
    ThompsonAllocation, AbstractOutcomeModel, RateOutcome, BinaryOutcome,
    probability_of_superiority, AdaptiveTrial, simulate_trial, adaptive_summary, infection_hazard
export site_hazards
export intracluster_correlation, cluster_sample_size, cluster_power, cases_needed, permutation_test
export AbstractSpending, OBrienFlemingSpending, PocockSpending, sequential_boundaries, crossing_probability, z_statistic, group_sequential
export AbstractScoreBoundary, TriangularTest, OneSidedRepeatedTest, score_statistics, monitor, stopping_distribution
export AbstractSingleArmRule, StoppingLine, SingleArmFutility, ThreeConclusionRule

include("streams.jl")
include("interface.jl")
include("designs.jl")
include("simulators.jl")
include("trial_data.jl")
include("arm_counts.jl")
include("estimators.jl")
include("frailty.jl")
include("cox.jl")
include("interval_censored.jl")
include("cluster_estimators.jl")
include("meta_analysis.jl")
include("operating_characteristics.jl")
include("sequential.jl")
include("group_sequential.jl")
include("score_boundaries.jl")
include("single_arm_rules.jl")
include("exact_superiority.jl")
include("other_illness.jl")
include("test_timing.jl")
include("diagnostic_tests.jl")
include("test_negative_data.jl")
include("test_negative_matching.jl")
include("test_negative_estimators.jl")
include("cohort_data.jl")
include("conditional_logistic.jl")
include("case_ascertained.jl")
include("case_finding.jl")
include("sample_size.jl")
include("permutation.jl")
include("adaptive.jl")
include("sites.jl")

include("public.jl")

end
