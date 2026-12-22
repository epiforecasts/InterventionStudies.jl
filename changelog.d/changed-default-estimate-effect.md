`AbstractEstimator` has a default `estimate_effect`, which turns the result of `log_ratio_se` into an effect with a Wald interval. An estimator written outside the package needs only `log_ratio_se`.
