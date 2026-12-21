A case-finding method must define `scheduled_visits`; there is no default of zero, so one that forgets it raises a `MethodError` rather than undercounting the cost.
