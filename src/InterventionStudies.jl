"""
Estimation of the effects of interventions against infectious diseases from
trials and observational studies in simulated outbreaks.

Analyses work on a study table with one row per person in the population,
from any model that can write one.
"""
module InterventionStudies

using DataFrames: DataFrame
using LinearAlgebra: Symmetric, logdet
using SpecialFunctions: loggamma
using Distributions: Binomial, Gamma, Normal, Poisson, TDist, cdf, ccdf, pdf, quantile
using Random: Random, AbstractRNG, randexp, shuffle
using Statistics: mean, var
using Tables: Tables

export AbstractDesign, IndividuallyRandomised, ClusterRandomised, RingTrial, SteppedWedge, crossover_time
export AbstractUnit, Individuals, Clusters, Rings
export add_design, person_table, trial_data
export ArmCounts, arm_counts
export AbstractEstimator, AttackRateRatio, CumulativeHazardRatio, CoxHazardRatio
export AbstractFrailty, LogNormalFrailty, GammaFrailty
export ClusterRiskRatio, TestNegativeOddsRatio, test_negative_data, case_ascertained_data
export AbstractOtherIllness, RecurrentIllness, ImmunisingIllness
export estimate_effect, operating_characteristics
export AbstractAllocationRule, FixedAllocation, ThompsonAllocation, AdaptiveTrial, simulate_trial, infection_hazard
export ExternalHazard, AbstractHazardEffect, LeakyEffect, AllOrNothingEffect, LeakyOrNothingEffect
export site_hazards, site_risk, rank_sites, simulate_site_trial
export intracluster_correlation, cluster_sample_size, permutation_test
export AbstractSpending, OBrienFlemingSpending, PocockSpending, sequential_boundaries, crossing_probability, z_statistic, group_sequential

include("interface.jl")
include("designs.jl")
include("simulators.jl")
include("trial_data.jl")
include("arm_counts.jl")
include("estimators.jl")
include("frailty.jl")
include("cox.jl")
include("cluster_estimators.jl")
include("operating_characteristics.jl")
include("sequential.jl")
include("group_sequential.jl")
include("test_negative.jl")
include("case_ascertained.jl")
include("sample_size.jl")
include("permutation.jl")
include("adaptive.jl")
include("sites.jl")
include("external_hazard.jl")

include("public.jl")

end
