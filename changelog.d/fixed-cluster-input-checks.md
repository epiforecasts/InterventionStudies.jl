`cluster_sample_size` and `cluster_power` throw an `ArgumentError` for a risk, `icc`, `alpha` or `power` outside 0 to 1 and for a `cluster_size` below 1, instead of returning a meaningless number.
