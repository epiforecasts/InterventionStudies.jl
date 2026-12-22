`simulate_trial` for an `AdaptiveTrial` now throws an `ArgumentError` naming the rule if the rule returns an allocation probability outside 0 to 1, or `NaN`. It used to use the value unchecked.
