"""
    serology_data(data, test_times; observed = :symptomatic, entry = nothing, follow_up = nothing)

Interval-censored analysis data from trial data in which some infections, such
as symptomatic ones, are seen when they happen. The others are found by
serological tests. The result has the columns of `data` and two more,
`lower` and `upper`, for [`IntervalCoxHazardRatio`](@ref).

`data` is trial data with the columns `arm`, `time` and `event`, as
[`trial_data`](@ref) returns, and a column named by `observed` that is `true`
for the cases seen at their event time. Their interval holds only that time
(`lower == upper == time`). Any other case is found at the first of
`test_times` at or after its event time. Its interval runs from the test
before (or the start of the row) to that test. `test_times` are on the clock
of `time`.

`entry` names a column with the time from which each row is at risk, as
[`trial_data`](@ref) gives for a stepped-wedge trial. A row is taken to be
known uninfected at its entry, as after a test at enrolment, so its intervals
start no earlier than its entry. In a stepped-wedge trial that holds when the
clusters cross over at test times. Otherwise an infection found at the first
test after a crossover may have happened before it, in the control row.
Data with an entry column are analysed with `IntervalCoxHazardRatio(entry = :entry)`.

Follow-up of each row ends at its last test. After it, a trial cannot tell a
person infected without symptoms from one never infected: both test negative
at that test and have no symptoms. A row is therefore censored at its last
test unless it has a case found by then. `follow_up` names a column with the
end of follow-up of each row, so that its last test is the last of
`test_times` up to then. A row without a case is followed no further than its
`time`, where it leaves the risk set. Without `follow_up`, a row without a case
is followed to its `time` and a case to the last of `test_times`.
"""
function serology_data(
        data, test_times::AbstractVector{<:Real}; observed::Symbol = :symptomatic,
        entry::Union{Nothing, Symbol} = nothing, follow_up::Union{Nothing, Symbol} = nothing
    )
    tests = sort(Float64.(test_times))
    isempty(tests) && throw(ArgumentError("test_times must not be empty"))
    table = DataFrame(data; copycols = true)
    n = nrow(table)
    start = entry === nothing ? zeros(n) : Float64.(table[!, entry])
    lower, upper, event = Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Bool}(undef, n)
    for i in 1:n
        t = Float64(table.time[i])
        case = table.event[i]
        # A row without a case leaves the risk set at its time.
        until = follow_up === nothing ? (case ? last(tests) : t) :
            (case ? Float64(table[i, follow_up]) : min(Float64(table[i, follow_up]), t))
        # The last test of the row, or its start when it has none.
        k_last = searchsortedlast(tests, until)
        last_test = k_last == 0 ? start[i] : max(start[i], tests[k_last])
        k = searchsortedfirst(tests, t)
        if case && coalesce(table[i, observed], false) === true && t <= last_test
            lower[i], upper[i], event[i] = t, t, true
        elseif case && k <= k_last
            lower[i] = k == 1 ? start[i] : max(start[i], tests[k - 1])
            upper[i], event[i] = tests[k], true
        else
            lower[i], upper[i], event[i] = last_test, Inf, false
        end
    end
    table.lower = lower
    table.upper = upper
    table.event = event
    return table
end

"""
    IntervalCoxHazardRatio(; lower = :lower, upper = :upper, entry = nothing, strata = nothing)

Efficacy as one minus the hazard ratio (intervention over control) from a
proportional hazards model for interval-censored event times, with a Wald
interval on the log scale. Each row of the data has an event between the
columns named by `lower` and `upper`: at `lower` when the two are equal, in
the interval after `lower` up to `upper` when `upper` is larger, and after
`lower` (right-censored) when `upper` is `Inf`. [`serology_data`](@ref) gives
data of this kind. `entry` names a column with the time from which each row is
at risk, as for [`CoxHazardRatio`](@ref): a row starts at risk after its
`entry`, which is at or before its `lower` (before it, for an event at a known
time). Without `entry`, every row is at risk from time 0.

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
    entry::Union{Nothing, Symbol}
    strata::Union{Nothing, Symbol}
end

IntervalCoxHazardRatio(;
    lower::Symbol = :lower, upper::Symbol = :upper, entry::Union{Nothing, Symbol} = nothing,
    strata::Union{Nothing, Symbol} = nothing
) = IntervalCoxHazardRatio(lower, upper, entry, strata)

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
    entry = est.entry === nothing ? fill(-Inf, length(x)) :
        Float64.(Tables.getcolumn(columns, est.entry))
    all(@. entry < lo || (entry == lo && lo < hi)) ||
        throw(ArgumentError("every row must enter the risk set by its lower, and before an event at a known time"))
    event = isfinite.(hi)
    if !any(event .& x) || !any(event .& .!x)
        return (NaN, NaN)
    end
    groups = [_interval_groups(rows, x, lo, hi, entry) for rows in _strata_rows(_groups(columns, est.strata, length(x)))]
    return _interval_cox_fit(groups)
end

# The observations of one stratum, grouped by arm, by the masses of the
# baseline that their interval covers (those after the first `a` and up to the
# first `b`, with `b = 0` for a right-censored row) and by the first `c` masses,
# up to their entry, that they are known to have survived. Masses sit at the
# right ends of the innermost intervals of Turnbull. Masses up to the earliest
# entry in the stratum are left out: no row is at risk there.
function _interval_groups(rows, x, lo, hi, entry)
    # At a tie, an exact time opens its interval first. Intervals that close
    # there come next, then intervals that open after it. An entry closes like
    # the end of an interval: mass just before it costs that row nothing.
    endpoints = Tuple{Float64, Int}[]
    for i in rows
        exact = lo[i] == hi[i]
        push!(endpoints, (lo[i], exact ? 0 : 2))
        isfinite(hi[i]) && push!(endpoints, (hi[i], 1))
        isfinite(entry[i]) && push!(endpoints, (entry[i], 1))
    end
    sort!(endpoints)
    support = Float64[]
    for k in 1:(length(endpoints) - 1)
        last(endpoints[k]) != 1 && last(endpoints[k + 1]) == 1 && push!(support, first(endpoints[k + 1]))
    end
    unique!(support)
    earliest = minimum(entry[i] for i in rows)
    filter!(>(earliest), support)
    counts = Dict{Tuple{Bool, Int, Int, Int}, Int}()
    for i in rows
        a = lo[i] == hi[i] ? searchsortedfirst(support, lo[i]) - 1 : searchsortedlast(support, lo[i])
        b = isfinite(hi[i]) ? searchsortedlast(support, hi[i]) : 0
        c = searchsortedlast(support, entry[i])
        key = (x[i], a, b, c)
        counts[key] = get(counts, key, 0) + 1
    end
    return (
        masses = length(support),
        groups = [(x = k[1], a = k[2], b = k[3], c = k[4], n = v) for (k, v) in counts],
    )
end

# The log hazard ratio maximises the profile likelihood, the likelihood
# maximised over the baseline. By the envelope theorem its slope is the partial
# derivative of the likelihood at the maximising baseline. Newton's method runs
# on that slope, with its derivative and the standard error from central
# differences. The profile can have a kink where the maximising baseline
# switches between masses (see `_kept_masses`), so the search keeps a bracket
# on the sign of the slope and bisects it when a Newton step leaves it.
function _interval_cox_fit(strata)
    masses = [_initial_masses(s) for s in strata]
    slope(beta) = sum(_profile_slope!(h, s, beta) for (h, s) in zip(masses, strata))
    beta, step = 0.0, 1.0e-4
    below, above = -Inf, Inf
    converged = false
    for _ in 1:100
        g = slope(beta)
        isfinite(g) || return NaN, NaN
        g > 0 ? (below = beta) : (above = beta)
        curvature = (slope(beta + step) - slope(beta - step)) / (2 * step)
        next = curvature < 0 ? beta + clamp(-g / curvature, -1.0, 1.0) : beta + sign(g)
        if isfinite(below) && isfinite(above) && !(below < next < above)
            next = (below + above) / 2
        end
        change = next - beta
        beta = next
        if abs(change) < 1.0e-8 || above - below < 1.0e-8
            converged = true
            break
        end
    end
    converged || return NaN, NaN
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
# `beta` there, or `NaN` when the masses do not reach the maximum.
function _profile_slope!(h, stratum, beta)
    _maximise_masses!(h, stratum.groups, exp(beta)) || return NaN
    cumulative = [0.0; cumsum(h)]
    slope = 0.0
    for g in stratum.groups
        g.x || continue
        r = exp(beta)
        slope -= g.n * r * (cumulative[g.a + 1] - cumulative[g.c + 1])
        if g.b > 0
            delta = r * (cumulative[g.b + 1] - cumulative[g.a + 1])
            slope += g.n * delta / expm1(delta)
        end
    end
    return slope
end

# The likelihood is concave in the masses. Masses cannot be negative: Newton
# steps run on the masses that are positive or would grow. A step is projected
# back onto non-negative masses and halved until the likelihood rises. Late
# entry can leave directions in the masses without curvature, along which the
# likelihood is linear and a Newton step has no useful length. When no Newton
# step improves the likelihood, the step is damped with a growing ridge, which
# tends to a step along the gradient. Damped steps are tried only while the
# gradient is above `tolerance`. Below it, Newton steps still run until their
# gain falls to 1e-12 of the likelihood with the gradient still below it: the curvature of the profile comes
# from differences of slopes at nearby log hazard ratios, which need the
# masses re-maximised at each. Returns whether the masses satisfy the conditions for a
# maximum to `tolerance`: no gradient in the positive masses and none upwards
# in the masses at zero.
function _maximise_masses!(h, groups, risk)
    kept = _kept_masses(groups, risk, length(h))
    for j in eachindex(h)
        if kept[j] != j
            h[kept[j]] += h[j]
            h[j] = 0.0
        end
    end
    tolerance = 1.0e-6 * sum(g.n for g in groups; init = 0)
    ll, grad, curvature = _mass_derivatives(h, groups, risk)
    for _ in 1:1000
        free = findall(j -> kept[j] == j && (h[j] > 0 || grad[j] > 0), eachindex(h))
        violation = _mass_violation(h, grad, free)
        violation == 0 && return true
        improved = false
        for damping in (0.0, 1.0e-6, 1.0e-3, 1.0, 1.0e3, 1.0e6)
            damping > 0 && violation < tolerance && break
            step = zeros(length(h))
            step[free] = _newton_step(groups, curvature, grad, free, damping)
            scale = 1.0
            # Steps below the rounding of the masses cannot change them.
            smallest = eps() * maximum(h; init = 0.0) / maximum(abs, step; init = 0.0)
            trial = max.(h .+ step, 0.0)
            new_ll = _mass_loglik(trial, groups, risk)
            while !(new_ll > ll) && scale > max(1.0e-10, smallest)
                scale /= 2
                trial = max.(h .+ scale .* step, 0.0)
                new_ll = _mass_loglik(trial, groups, risk)
            end
            if new_ll > ll
                h .= trial
                improved = true
                break
            end
        end
        improved || break
        ll_old = ll
        ll, grad, curvature = _mass_derivatives(h, groups, risk)
        ll - ll_old <= 1.0e-12 * abs(ll) || continue
        free = findall(j -> kept[j] == j && (h[j] > 0 || grad[j] > 0), eachindex(h))
        _mass_violation(h, grad, free) < tolerance && break
    end
    free = findall(j -> kept[j] == j && (h[j] > 0 || grad[j] > 0), eachindex(h))
    return _mass_violation(h, grad, free) < tolerance
end

_mass_violation(h, grad, free) = maximum(j -> abs(grad[j]), free; init = 0.0)

# Masses covered by the same intervals with an event enter the event terms
# only through their sum, so the likelihood is linear in how that sum is
# shared between them and its maximum puts all of it on the mass with the
# largest gradient from the terms for survival. Late entry puts such masses
# inside one interval, and Newton steps between them would have no curvature.
# Each mass is mapped to the one that is kept for its set of intervals. A set
# is identified by a sum of pseudo-random integer weights of its intervals,
# exact in wrapping integer arithmetic.
function _kept_masses(groups, risk, m)
    signature = zeros(UInt64, m + 1)
    survival = zeros(m + 1)
    for (i, g) in enumerate(groups)
        r = g.x ? risk : 1.0
        survival[g.c + 1] -= g.n * r
        survival[g.a + 1] += g.n * r
        g.b > 0 || continue
        weight = _interval_weight(i)
        signature[g.a + 1] += weight
        signature[g.b + 1] -= weight
    end
    cumsum!(signature, signature)
    cumsum!(survival, survival)
    best = Dict{UInt64, Int}()
    for j in 1:m
        k = get(best, signature[j], j)
        survival[j] > survival[k] && (k = j)
        best[signature[j]] = k
    end
    return [best[signature[j]] for j in 1:m]
end

function _interval_weight(i)
    z = UInt64(i) * 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# The Newton step in the free masses. A group adds its curvature times a block
# of ones over the masses its interval covers, so the information is dense in
# the masses. In the cumulative sums of the free masses each group touches only
# the two sums at the ends of its interval, and the information is a sparse
# weighted graph Laplacian, solved by sparse Cholesky. A small ridge on the
# masses, which is tridiagonal in the cumulative sums, keeps it positive
# definite.
function _newton_step(groups, curvature, grad, free, damping = 0.0)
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
    ridge = max(1.0e-12, damping) * maximum(view(cumsum(covered), free))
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
# and B the sums of those masses. Both are conditional on survival to its
# entry, exp(-r C) for the first `c` masses.
function _mass_loglik(h, groups, risk)
    cumulative = [0.0; cumsum(h)]
    ll = 0.0
    for g in groups
        r = g.x ? risk : 1.0
        ll -= g.n * r * (cumulative[g.a + 1] - cumulative[g.c + 1])
        g.b > 0 || continue
        # A trial step can leave no mass in an interval with an event. Rounding
        # in the cumulative sums can then make its mass slightly negative.
        covered = cumulative[g.b + 1] - cumulative[g.a + 1]
        covered > 0 || return -Inf
        ll += g.n * log(-expm1(-r * covered))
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
        ll -= g.n * r * (cumulative[g.a + 1] - cumulative[g.c + 1])
        change[g.c + 1] -= g.n * r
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
