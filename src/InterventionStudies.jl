"""
Estimation of the effects of interventions against infectious diseases from
trials and observational studies in simulated outbreaks.

Analyses work on a study table with one row per person in the population,
from any model that can write one.
"""
module InterventionStudies

using DataFrames: DataFrame
using Distributions: Normal, TDist, quantile
using Random: Random, AbstractRNG
using Statistics: mean, var
using Tables: Tables

export AbstractDesign, IndividuallyRandomised, ClusterRandomised, add_design, trial_data
export ArmCounts, arm_counts
export AbstractEstimator, AttackRateRatio, CumulativeHazardRatio, CoxHazardRatio
export ClusterRiskRatio
export estimate_effect, operating_characteristics

include("designs.jl")
include("trial_data.jl")
include("arm_counts.jl")
include("estimators.jl")
include("cox.jl")
include("cluster_estimators.jl")
include("operating_characteristics.jl")

end
