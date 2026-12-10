"""
    serology_data(data, test_times; observed = :symptomatic)

Interval-censored analysis data from trial data in which some infections, such
as symptomatic ones, are seen when they happen. The others are found by
serological tests. The result has the columns of `data` and two more,
`lower` and `upper`, for [`IntervalCoxHazardRatio`](@ref).

`data` is trial data with the columns `arm`, `time` and `event`, as
[`trial_data`](@ref) returns, and a column named by `observed` that is `true`
for the cases seen at their event time. Their interval holds only that time
(`lower == upper == time`). Any other case is found at the first of
`test_times` at or after its event time. Its interval runs from the test
before (or the start of follow-up) to that test. People without a case are
known to be uninfected up to their `time`, and their interval runs from then
to `Inf`. `test_times` are on the clock of `time`, from the start of
follow-up.

Follow-up ends at the last test. After it, a trial cannot tell a person
infected without symptoms from one never infected: both test negative at the
last test and have no symptoms. Every person still uninfected at the last test
is therefore censored there, with the interval from the last test to `Inf`,
whether or not they become a case later, with or without symptoms.
"""
function serology_data(data, test_times::AbstractVector{<:Real}; observed::Symbol = :symptomatic)
    tests = sort(Float64.(test_times))
    isempty(tests) && throw(ArgumentError("test_times must not be empty"))
    first(tests) > 0 || throw(ArgumentError("test_times must be after the start of follow-up"))
    table = DataFrame(data; copycols = true)
    n = nrow(table)
    lower, upper, event = Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Bool}(undef, n)
    end_of_tests = last(tests)
    for i in 1:n
        t = Float64(table.time[i])
        if !table.event[i] || t > end_of_tests
            lower[i], upper[i], event[i] = min(t, end_of_tests), Inf, false
        elseif coalesce(table[i, observed], false) === true
            lower[i], upper[i], event[i] = t, t, true
        else
            k = searchsortedfirst(tests, t)
            lower[i] = k == 1 ? 0.0 : tests[k - 1]
            upper[i], event[i] = tests[k], true
        end
    end
    table.lower = lower
    table.upper = upper
    table.event = event
    return table
end

"""
    IntervalCoxHazardRatio(; lower = :lower, upper = :upper, strata = nothing)

Efficacy as one minus the hazard ratio (intervention over control) from a
proportional hazards model for interval-censored event times, with a Wald
interval on the log scale. Each row of the data has an event between the
columns named by `lower` and `upper`: at `lower` when the two are equal, in
the interval after `lower` up to `upper` when `upper` is larger, and after
`lower` (right-censored) when `upper` is `Inf`. [`serology_data`](@ref) gives
data of this kind.

The baseline survival is left unspecified, as in a Cox model: the survival
of the intervention arm is that of the control arm raised to the power of the
hazard ratio. The baseline drops only in the innermost intervals of Turnbull. The model is fitted by maximum likelihood over the log hazard ratio
and these drops, as `ic_sp` of the R package icenReg fits it. The standard
error is from the curvature of the profile likelihood of the log hazard ratio. With every event time known exactly,
the estimate is close to that of [`CoxHazardRatio`](@ref). `strata` names a
column within which the baseline may differ, as for [`CoxHazardRatio`](@ref).
"""
struct IntervalCoxHazardRatio <: AbstractEstimator
    lower::Symbol
    upper::Symbol
    strata::Union{Nothing, Symbol}
end

IntervalCoxHazardRatio(;
    lower::Symbol = :lower, upper::Symbol = :upper, strata::Union{Nothing, Symbol} = nothing
) = IntervalCoxHazardRatio(lower, upper, strata)

"""
    estimate_effect(estimator::IntervalCoxHazardRatio, data; level = 0.95)

Estimate efficacy from data with the columns `arm` and those named by the
estimator. Returns a named tuple `(effect, lower, upper)`, all `NaN` when
either arm has no events.
"""
function estimate_effect(est::IntervalCoxHazardRatio, data; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    columns = Tables.columntable(data)
    x = [string(a) == "intervention" for a in columns.arm]
    lo = Float64.(Tables.getcolumn(columns, est.lower))
    hi = Float64.(Tables.getcolumn(columns, est.upper))
    all(lo .<= hi) || throw(ArgumentError("lower must not be above upper"))
    all(isfinite, lo) || throw(ArgumentError("lower must be finite"))
    event = isfinite.(hi)
    if !any(event .& x) || !any(event .& .!x)
        return (effect = NaN, lower = NaN, upper = NaN)
    end
    groups = [_interval_groups(rows, x, lo, hi) for rows in _strata_rows(_groups(columns, est.strata, length(x)))]
    beta, se = _interval_cox_fit(groups)
    return _effect_interval(beta, se, level)
end

# The observations of one stratum, grouped by arm and by the masses of the
# baseline that their interval covers: those after the first `a` and up to the
# first `b` (`b = 0` for a right-censored row). Masses sit at the right ends of
# the innermost intervals of Turnbull.
function _interval_groups(rows, x, lo, hi)
    # At a tie, an exact time opens its interval first. Intervals that close
    # there come next, then intervals that open after it.
    endpoints = Tuple{Float64, Int}[]
    for i in rows
        exact = lo[i] == hi[i]
        push!(endpoints, (lo[i], exact ? 0 : 2))
        isfinite(hi[i]) && push!(endpoints, (hi[i], 1))
    end
    sort!(endpoints)
    support = Float64[]
    for k in 1:(length(endpoints) - 1)
        last(endpoints[k]) != 1 && last(endpoints[k + 1]) == 1 && push!(support, first(endpoints[k + 1]))
    end
    unique!(support)
    counts = Dict{Tuple{Bool, Int, Int}, Int}()
    for i in rows
        a = lo[i] == hi[i] ? searchsortedfirst(support, lo[i]) - 1 : searchsortedlast(support, lo[i])
        b = isfinite(hi[i]) ? searchsortedlast(support, hi[i]) : 0
        key = (x[i], a, b)
        counts[key] = get(counts, key, 0) + 1
    end
    return (masses = length(support), groups = [(x = k[1], a = k[2], b = k[3], n = v) for (k, v) in counts])
end

# The log hazard ratio maximises the profile likelihood, the likelihood
# maximised over the baseline. By the envelope theorem its slope is the partial
# derivative of the likelihood at the maximising baseline. Newton's method runs
# on that slope, with its derivative and the standard error from central
# differences.
function _interval_cox_fit(strata)
    masses = [_initial_masses(s) for s in strata]
    slope(beta) = sum(_profile_slope!(h, s, beta) for (h, s) in zip(masses, strata))
    beta, step = 0.0, 1.0e-4
    for _ in 1:50
        g = slope(beta)
        curvature = (slope(beta + step) - slope(beta - step)) / (2 * step)
        curvature < 0 || return NaN, NaN
        change = clamp(-g / curvature, -1.0, 1.0)
        beta += change
        abs(change) < 1.0e-8 && break
    end
    curvature = (slope(beta + step) - slope(beta - step)) / (2 * step)
    return beta, curvature < 0 ? 1 / sqrt(-curvature) : NaN
end

function _initial_masses(stratum)
    events = sum(g.n for g in stratum.groups if g.b > 0; init = 0)
    total = sum(g.n for g in stratum.groups)
    return fill(events / total / max(stratum.masses, 1), stratum.masses)
end

# Maximises the likelihood of one stratum over its baseline masses `h` (in
# place) at the log hazard ratio `beta`, and returns the partial derivative in
# `beta` there.
function _profile_slope!(h, stratum, beta)
    _maximise_masses!(h, stratum.groups, exp(beta))
    cumulative = [0.0; cumsum(h)]
    slope = 0.0
    for g in stratum.groups
        g.x || continue
        r = exp(beta)
        slope -= g.n * r * cumulative[g.a + 1]
        if g.b > 0
            delta = r * (cumulative[g.b + 1] - cumulative[g.a + 1])
            slope += g.n * delta / expm1(delta)
        end
    end
    return slope
end

# The likelihood is concave in the masses. Masses cannot be negative: Newton
# steps run on the masses that are positive or would grow. A step is projected
# back onto non-negative masses and halved until the likelihood rises.
function _maximise_masses!(h, groups, risk)
    ll, grad, hess = _mass_derivatives(h, groups, risk)
    for _ in 1:200
        free = findall(j -> h[j] > 0 || grad[j] > 0, eachindex(h))
        isempty(free) && break
        information = Symmetric(-hess[free, free])
        ridge = 1.0e-12 * maximum(abs, information)
        factor = cholesky(information + ridge * I; check = false)
        while !issuccess(factor)
            ridge = 10 * max(ridge, 1.0e-12)
            factor = cholesky(information + ridge * I; check = false)
        end
        step = zeros(length(h))
        step[free] = factor \ grad[free]
        scale = 1.0
        trial = max.(h .+ step, 0.0)
        new_ll = _mass_derivatives(trial, groups, risk)[1]
        while !(new_ll >= ll) && scale > 1.0e-10
            scale /= 2
            trial = max.(h .+ scale .* step, 0.0)
            new_ll = _mass_derivatives(trial, groups, risk)[1]
        end
        new_ll >= ll || break
        change = maximum(abs, trial .- h; init = 0.0)
        h .= trial
        ll_old = ll
        ll, grad, hess = _mass_derivatives(h, groups, risk)
        ll - ll_old < 1.0e-13 * max(1.0, abs(ll)) && change < 1.0e-10 * max(1.0, maximum(h)) && break
    end
    return h
end

# The log likelihood of one stratum with its gradient and Hessian in the
# baseline masses. A group with `a` masses before its interval and `b` up to
# its end has survival exp(-r A) at the start and exp(-r B) at the end, with r
# the hazard ratio of its arm and A and B the sums of those masses.
function _mass_derivatives(h, groups, risk)
    m = length(h)
    cumulative = [0.0; cumsum(h)]
    ll = 0.0
    grad = zeros(m)
    hess = zeros(m, m)
    for g in groups
        r = g.x ? risk : 1.0
        ll -= g.n * r * cumulative[g.a + 1]
        for j in 1:g.a
            grad[j] -= g.n * r
        end
        g.b > 0 || continue
        delta = r * (cumulative[g.b + 1] - cumulative[g.a + 1])
        ll += g.n * log(-expm1(-delta))
        slope = g.n * r / expm1(delta)
        curvature = g.n * r^2 * exp(-delta) / expm1(-delta)^2
        for j in (g.a + 1):g.b
            grad[j] += slope
            for k in (g.a + 1):j
                hess[k, j] -= curvature
            end
        end
    end
    for j in 1:m, k in 1:(j - 1)
        hess[j, k] = hess[k, j]
    end
    return ll, grad, hess
end
