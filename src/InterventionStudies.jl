"""
Estimation of vaccine efficacy from trials and other intervention studies
in simulated outbreaks.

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
