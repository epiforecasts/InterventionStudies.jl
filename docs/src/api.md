# API reference

Names the package does not export are for [extending the package](extending.md) and are called with the module name.

## Designs and study data

```@autodocs
Modules = [InterventionStudies]
Pages = ["src/InterventionStudies.jl", "src/designs.jl", "src/simulators.jl", "src/trial_data.jl", "src/arm_counts.jl", "src/interface.jl"]
```

## Estimators

```@autodocs
Modules = [InterventionStudies]
Pages = ["src/estimators.jl", "src/cox.jl", "src/frailty.jl", "src/interval_censored.jl", "src/cluster_estimators.jl", "src/meta_analysis.jl", "src/conditional_logistic.jl"]
```

## Observational studies

```@autodocs
Modules = [InterventionStudies]
Pages = ["src/other_illness.jl", "src/test_timing.jl", "src/diagnostic_tests.jl", "src/test_negative_data.jl", "src/test_negative_matching.jl", "src/test_negative_estimators.jl", "src/cohort_data.jl", "src/case_ascertained.jl", "src/case_finding.jl"]
```

## Planning a study

```@autodocs
Modules = [InterventionStudies]
Pages = ["src/operating_characteristics.jl", "src/permutation.jl", "src/sample_size.jl", "src/sites.jl"]
```

## Adaptive trials

```@autodocs
Modules = [InterventionStudies]
Pages = ["src/adaptive.jl"]
```

## Stopping rules and sequential analysis

```@autodocs
Modules = [InterventionStudies]
Pages = ["src/sequential.jl", "src/group_sequential.jl", "src/score_boundaries.jl", "src/single_arm_rules.jl", "src/exact_superiority.jl"]
```
