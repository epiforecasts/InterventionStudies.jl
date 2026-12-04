"""
Simulation and analysis of studies that evaluate interventions against
infectious diseases, such as vaccine trials and test-negative studies.

Analyses work on a study table with one row per person in the population,
from any model that can write one.
"""
module InterventionStudies

using Distributions: Normal, quantile
using Tables: Tables

export ArmCounts, arm_counts
export AbstractEstimator, AttackRateRatio, CumulativeHazardRatio, estimate_efficacy

include("arm_counts.jl")
include("estimators.jl")

end
