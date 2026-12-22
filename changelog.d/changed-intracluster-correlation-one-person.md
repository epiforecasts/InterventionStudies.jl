`intracluster_correlation` throws an `ArgumentError` when every cluster has one person, where it used to return `NaN`. It still returns `NaN` when every person or no person is a case.
