"""
Estimation of vaccine efficacy from trials and other intervention studies
in simulated outbreaks.

Analyses work on a study table with one row per person in the population,
from any model that can write one.
"""
module InterventionStudies

using DataFrames: DataFrame
using Distributions: Normal, quantile
using Random: Random, AbstractRNG
using Statistics: mean
using StatsAPI: fit, coef, stderror
using Survival: CoxModel, EventTime
using Tables: Tables

export AbstractDesign, IndividuallyRandomised, add_design, trial_data
export ArmCounts, arm_counts
export AbstractEstimator, AttackRateRatio, CumulativeHazardRatio, CoxHazardRatio
export estimate_efficacy, operating_characteristics

include("designs.jl")
include("trial_data.jl")
include("arm_counts.jl")
include("estimators.jl")
include("cox.jl")
include("operating_characteristics.jl")

end
