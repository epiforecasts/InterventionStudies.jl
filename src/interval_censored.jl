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
hazard ratio. The baseline drops only in the innermost intervals of Turnbull.
The model is fitted by maximum likelihood over the log hazard ratio and these
drops, as `ic_sp` of the R package icenReg fits it. The standard error is from
the curvature of the profile likelihood of the log hazard ratio. With every
event time known exactly, the estimate is close to that of
[`CoxHazardRatio`](@ref). `strata` names a column within which the baseline
may differ, as for [`CoxHazardRatio`](@ref). The estimate can be pooled across
strata with [`InverseVarianceMeta`](@ref).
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
    return _effect_interval(log_ratio_se(est, data)..., level)
end

function log_ratio_se(est::IntervalCoxHazardRatio, data)
    columns = Tables.columntable(data)
    x = [string(a) == "intervention" for a in columns.arm]
    lo = Float64.(Tables.getcolumn(columns, est.lower))
    hi = Float64.(Tables.getcolumn(columns, est.upper))
    all(lo .<= hi) || throw(ArgumentError("lower must not be above upper"))
    all(isfinite, lo) || throw(ArgumentError("lower must be finite"))
    event = isfinite.(hi)
    if !any(event .& x) || !any(event .& .!x)
        return (NaN, NaN)
    end
    groups = [_interval_groups(rows, x, lo, hi) for rows in _strata_rows(_groups(columns, est.strata, length(x)))]
    return _interval_cox_fit(groups)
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
    ll, grad, curvature = _mass_derivatives(h, groups, risk)
    for _ in 1:200
        free = findall(j -> h[j] > 0 || grad[j] > 0, eachindex(h))
        isempty(free) && break
        step = zeros(length(h))
        step[free] = _newton_step(groups, curvature, grad, free)
        scale = 1.0
        trial = max.(h .+ step, 0.0)
        new_ll = _mass_loglik(trial, groups, risk)
        while !(new_ll >= ll) && scale > 1.0e-10
            scale /= 2
            trial = max.(h .+ scale .* step, 0.0)
            new_ll = _mass_loglik(trial, groups, risk)
        end
        new_ll >= ll || break
        change = maximum(abs, trial .- h; init = 0.0)
        h .= trial
        ll_old = ll
        ll, grad, curvature = _mass_derivatives(h, groups, risk)
        ll - ll_old < 1.0e-13 * max(1.0, abs(ll)) && change < 1.0e-10 * max(1.0, maximum(h)) && break
    end
    return h
end

# The Newton step in the free masses. A group adds its curvature times a block
# of ones over the masses its interval covers, so the information is dense in
# the masses. In the cumulative sums of the free masses each group touches only
# the two sums at the ends of its interval, and the information is a sparse
# weighted graph Laplacian, solved by sparse Cholesky. A small ridge on the
# masses, which is tridiagonal in the cumulative sums, keeps it positive
# definite.
function _newton_step(groups, curvature, grad, free)
    m, nfree = length(grad), length(free)
    # node[j + 1] counts the free masses among the first j.
    node = zeros(Int, m + 1)
    for j in free
        node[j + 1] = 1
    end
    cumsum!(node, node)
    rows, cols, values = Int[], Int[], Float64[]
    covered = zeros(m + 1)
    for (g, c) in zip(groups, curvature)
        g.b > 0 || continue
        covered[g.a + 1] += c
        covered[g.b + 1] -= c
        p, q = node[g.a + 1], node[g.b + 1]
        p == q && continue
        push!(rows, q), push!(cols, q), push!(values, c)
        p > 0 || continue
        append!(rows, (p, p, q)), append!(cols, (p, q, p)), append!(values, (c, -c, -c))
    end
    information = sparse(rows, cols, values, nfree, nfree)
    differences = spdiagm(0 => [fill(2.0, nfree - 1); 1.0], 1 => fill(-1.0, nfree - 1), -1 => fill(-1.0, nfree - 1))
    # The largest entry of the information in the masses is on its diagonal.
    ridge = 1.0e-12 * maximum(view(cumsum(covered), free))
    factor = cholesky(Symmetric(information + ridge * differences); check = false)
    while !issuccess(factor)
        ridge = 10 * max(ridge, 1.0e-12)
        factor = cholesky(Symmetric(information + ridge * differences); check = false)
    end
    g = grad[free]
    cumulative_step = factor \ (g .- [g[2:end]; 0.0])
    return diff([0.0; cumulative_step])
end

# The log likelihood of one stratum in the baseline masses. A group with `a`
# masses before its interval and `b` up to its end has survival exp(-r A) at
# the start and exp(-r B) at the end, with r the hazard ratio of its arm and A
# and B the sums of those masses.
function _mass_loglik(h, groups, risk)
    cumulative = [0.0; cumsum(h)]
    ll = 0.0
    for g in groups
        r = g.x ? risk : 1.0
        ll -= g.n * r * cumulative[g.a + 1]
        g.b > 0 || continue
        ll += g.n * log(-expm1(-r * (cumulative[g.b + 1] - cumulative[g.a + 1])))
    end
    return ll
end

# The log likelihood of one stratum with its gradient in the baseline masses
# and, for each group, the curvature of its term in the sum of the masses its
# interval covers. The gradient adds a constant over a range of masses for each
# group, accumulated as differences.
function _mass_derivatives(h, groups, risk)
    m = length(h)
    cumulative = [0.0; cumsum(h)]
    ll = 0.0
    change = zeros(m + 1)
    curvature = zeros(length(groups))
    for (i, g) in enumerate(groups)
        r = g.x ? risk : 1.0
        ll -= g.n * r * cumulative[g.a + 1]
        change[1] -= g.n * r
        change[g.a + 1] += g.n * r
        g.b > 0 || continue
        delta = r * (cumulative[g.b + 1] - cumulative[g.a + 1])
        ll += g.n * log(-expm1(-delta))
        slope = g.n * r / expm1(delta)
        change[g.a + 1] += slope
        change[g.b + 1] -= slope
        curvature[i] = g.n * r^2 * exp(-delta) / expm1(-delta)^2
    end
    return ll, cumsum(change)[1:m], curvature
end
