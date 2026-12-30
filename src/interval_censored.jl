"""
    serology_data(data, test_times; observed = :symptomatic, entry = nothing, crossover = nothing,
                  person = nothing, follow_up = nothing)

Interval-censored analysis data from trial data in which some infections, such
as symptomatic ones, are seen when they happen. The others are found by
serological tests. The result has the columns of `data` and two more,
`lower` and `upper`, for [`interval_cox_loglikelihood`](@ref).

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
start no earlier than its entry. Data with an entry column are analysed with
`interval_cox_loglikelihood(data; entry = :entry)`.

`crossover` and `person` name the columns with the crossover time and the
identity of the person, as [`analysis_data`](@ref) gives them. The rows of a
person are merged into one, from the first entry to the end of the last row,
with the `crossover` column kept, for
`interval_cox_loglikelihood(data; entry = :entry, crossover = :crossover)`. The rows of
a person must follow on from each other, so `count_from` of
[`analysis_data`](@ref) must be zero.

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
        entry::Union{Nothing, Symbol} = nothing, crossover::Union{Nothing, Symbol} = nothing,
        person::Union{Nothing, Symbol} = nothing, follow_up::Union{Nothing, Symbol} = nothing
    )
    tests = sort(Float64.(test_times))
    isempty(tests) && throw(ArgumentError("test_times must not be empty"))
    (crossover === nothing) == (person === nothing) ||
        throw(ArgumentError("crossover and person must be given together"))
    crossover !== nothing && entry === nothing &&
        throw(ArgumentError("crossover needs entry"))
    table = DataFrame(data; copycols = true)
    if crossover !== nothing
        last_row, first_entry = Dict{Any, Int}(), Dict{Any, Float64}()
        for (i, p) in enumerate(table[!, person])
            if haskey(last_row, p)
                table.time[last_row[p]] == table[i, entry] ||
                    throw(ArgumentError("the rows of a person must follow on from each other"))
            else
                first_entry[p] = table[i, entry]
            end
            last_row[p] = i
        end
        table = table[sort!(collect(values(last_row))), :]
        table[!, entry] = [first_entry[p] for p in table[!, person]]
    end
    n = nrow(table)
    start = entry === nothing ? zeros(n) : Float64.(table[!, entry])
    lower, upper, event = Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Bool}(undef, n)
    for i in 1:n
        t = Float64(table.time[i])
        case = _yes_no(table.event[i], :event)
        # A row without a case leaves the risk set at its time.
        until = follow_up === nothing ? (case ? last(tests) : t) :
            (case ? Float64(table[i, follow_up]) : min(Float64(table[i, follow_up]), t))
        # The last test of the row, or its start when it has none.
        k_last = searchsortedlast(tests, until)
        last_test = k_last == 0 ? start[i] : max(start[i], tests[k_last])
        k = searchsortedfirst(tests, t)
        if case && _yes_no(table[i, observed], observed) && t <= last_test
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
    interval_cox_loglikelihood(data; lower = :lower, upper = :upper, entry = nothing,
                               crossover = nothing, strata = nothing) -> IntervalCoxLikelihood

The log-likelihood of a proportional hazards model for interval-censored event
times, as a function of the log hazard ratio (intervention over control) and
the baseline. Each row of `data` has an event between the columns named by
`lower` and `upper`: at `lower` when the two are equal, in the interval after
`lower` up to `upper` when `upper` is larger, and after `lower`
(right-censored) when `upper` is `Inf`. [`serology_data`](@ref) gives data of
this kind.

`entry` names a column with the time from which each row is at risk, as for
[`CoxHazardRatio`](@ref): a row starts at risk after its `entry`, which is at
or before its `lower` (before it, for an event at a known time). Without
`entry`, every row is at risk from time 0. `crossover` names a column with the
time at which a row changes from control to intervention, as `serology_data`
gives for a stepped-wedge trial: the row has the control hazard up to it and
the intervention hazard after it, and `arm` is not used. Without `crossover`,
the column `arm` gives the arm. `strata` names a column within which the
baseline may differ.

The baseline is left unspecified, as in a Cox model: the survival of the
intervention arm is that of the control arm raised to the power of the hazard
ratio. Its cumulative hazard rises only in the innermost intervals of Turnbull,
split at any entry or crossover inside them, by a non-negative mass in each. The parameters are the log hazard ratio and
`ℓ.n_masses` masses, stratum by stratum, for the returned likelihood `ℓ`.
`ℓ(beta, masses)` returns the log-likelihood, and `-Inf` when a mass is
negative or an interval with an event has no mass. It accepts any real element type, and
automatic differentiation can give its derivatives. [`InterventionStudies.loglikelihood_gradient!`](@ref)
gives the gradient directly, which is much faster when there are many masses.
Its maximum over all the parameters is the estimate of `ic_sp` in the R
package icenReg; the
documentation page [Fitting a model to a study](@ref) shows a fit.
"""
function interval_cox_loglikelihood(
        data; lower::Symbol = :lower, upper::Symbol = :upper, entry::Union{Nothing, Symbol} = nothing,
        crossover::Union{Nothing, Symbol} = nothing, strata::Union{Nothing, Symbol} = nothing
    )
    columns = Tables.columntable(data)
    _check_entry_named(columns, entry)
    n = length(Tables.getcolumn(columns, lower))
    cross = crossover === nothing ?
        [i ? -Inf : Inf for i in _intervention_rows(columns.arm)] :
        Float64.(Tables.getcolumn(columns, crossover))
    lo = Float64.(Tables.getcolumn(columns, lower))
    hi = Float64.(Tables.getcolumn(columns, upper))
    all(lo .<= hi) || throw(ArgumentError("lower must not be above upper"))
    all(isfinite, lo) || throw(ArgumentError("lower must be finite"))
    entry_time = entry === nothing ? fill(-Inf, n) :
        Float64.(Tables.getcolumn(columns, entry))
    all(@. entry_time < lo || (entry_time == lo && lo < hi)) ||
        throw(ArgumentError("every row must enter the risk set by its lower, and before an event at a known time"))
    keys = _groups(columns, strata, n)
    order = unique(keys)
    stratum_groups = [
        _interval_groups(findall(isequal(key), keys), cross, lo, hi, entry_time) for key in order
    ]
    return IntervalCoxLikelihood(
        stratum_groups,
        sum(s.masses for s in stratum_groups; init = 0),
        reduce(vcat, [fill(key, s.masses) for (key, s) in zip(order, stratum_groups)]; init = eltype(keys)[]),
        reduce(vcat, [s.lower for s in stratum_groups]; init = Float64[]),
        reduce(vcat, [s.upper for s in stratum_groups]; init = Float64[]),
    )
end

"""
    IntervalCoxLikelihood

The log-likelihood that [`interval_cox_loglikelihood`](@ref) returns. Call it
as `ℓ(beta, masses)`. `ℓ.n_masses` is the number of baseline masses. For each
mass, in the order `ℓ` takes them, `ℓ.stratum` gives its stratum, and
`ℓ.lower` and `ℓ.upper` give the interval in which the cumulative baseline
hazard of the stratum rises by the mass: after `lower` and up to `upper`, or at
`upper` when the two are equal. These are the innermost intervals of Turnbull,
split at any entry or crossover inside them. Strata come in the order in which
they first appear in the data, and the masses of a stratum in time order.
Without `strata`, every mass is in stratum `1`.
"""
struct IntervalCoxLikelihood{G, K}
    strata::Vector{G}
    n_masses::Int
    stratum::Vector{K}
    lower::Vector{Float64}
    upper::Vector{Float64}
end

function (ℓ::IntervalCoxLikelihood)(beta::Real, masses::AbstractVector{<:Real})
    length(masses) == ℓ.n_masses ||
        throw(DimensionMismatch("expected $(ℓ.n_masses) masses, got $(length(masses))"))
    T = float(promote_type(typeof(beta), eltype(masses)))
    any(<(0), masses) && return T(-Inf)
    risk = exp(beta)
    ll = zero(T)
    offset = 0
    for s in ℓ.strata
        h = view(masses, (offset + 1):(offset + s.masses))
        offset += s.masses
        cumulative = [zero(T); cumsum(h)]
        for g in s.groups
            ll -= g.n * _hazard(cumulative, g.c, g.a, g.s, risk)
            g.b > 0 || continue
            delta = _hazard(cumulative, g.a, g.b, g.s, risk)
            delta > 0 || return T(-Inf)
            ll += g.n * log(-expm1(-delta))
        end
    end
    return ll
end

"""
    InterventionStudies.loglikelihood_gradient!(gradient, ℓ::IntervalCoxLikelihood, beta, masses)

The log-likelihood `ℓ(beta, masses)`, with its gradient written into
`gradient`: the derivative in `beta` first, then those in the masses. The cost
is linear in the number of rows and masses, where automatic differentiation in
forward mode grows with their product.
"""
function loglikelihood_gradient!(gradient::AbstractVector, ℓ::IntervalCoxLikelihood, beta::Real, masses::AbstractVector{<:Real})
    length(gradient) == ℓ.n_masses + 1 ||
        throw(DimensionMismatch("gradient must have length $(ℓ.n_masses + 1)"))
    ll = ℓ(beta, masses)
    isfinite(ll) || (fill!(gradient, NaN); return ll)
    risk = exp(beta)
    slope = 0.0
    offset = 0
    for s in ℓ.strata
        range = (offset + 1):(offset + s.masses)
        offset += s.masses
        h = collect(Float64, view(masses, range))
        _, grad = _mass_derivatives(h, s.groups, risk)
        gradient[range .+ 1] .= grad
        cumulative = [0.0; cumsum(h)]
        for g in s.groups
            slope -= g.n * risk * _treated(cumulative, g.c, g.a, g.s)
            g.b > 0 || continue
            delta = _hazard(cumulative, g.a, g.b, g.s, risk)
            slope += g.n * risk * _treated(cumulative, g.a, g.b, g.s) / expm1(delta)
        end
    end
    gradient[1] = slope
    return ll
end

# The observations of one stratum, grouped by the first `s` masses of the
# baseline, which have the control hazard (the later ones have the intervention
# hazard), by the masses that their interval covers (those after the first `a`
# and up to the first `b`, with `b = 0` for a right-censored row) and by the
# first `c` masses, up to their entry, that they are known to have survived.
# Masses sit at the right ends of the innermost intervals of Turnbull. Masses
# up to the earliest entry in the stratum are left out: no row is at risk there.
function _interval_groups(rows, cross, lo, hi, entry)
    # At a tie, an exact time opens its interval first. Intervals that close
    # there come next, then intervals that open after it. An entry closes like
    # the end of an interval: mass just before it costs that row nothing.
    endpoints = Tuple{Float64, Int}[]
    for i in rows
        exact = lo[i] == hi[i]
        push!(endpoints, (lo[i], exact ? 0 : 2))
        isfinite(hi[i]) && push!(endpoints, (hi[i], 1))
        isfinite(entry[i]) && push!(endpoints, (entry[i], 1))
        if lo[i] < cross[i] < hi[i] && isfinite(cross[i])
            push!(endpoints, (cross[i], 1), (cross[i], 2))
        end
    end
    sort!(endpoints)
    # Each innermost interval runs from an opening endpoint to the closing one
    # after it. Of intervals that close at the same time, the innermost opens
    # last.
    innermost = Dict{Float64, Float64}()
    for k in 1:(length(endpoints) - 1)
        if last(endpoints[k]) != 1 && last(endpoints[k + 1]) == 1
            right = first(endpoints[k + 1])
            innermost[right] = max(get(innermost, right, -Inf), first(endpoints[k]))
        end
    end
    earliest = minimum(entry[i] for i in rows)
    support = sort!(filter!(>(earliest), collect(keys(innermost))))
    left = [innermost[t] for t in support]
    counts = Dict{Tuple{Int, Int, Int, Int}, Int}()
    for i in rows
        a = lo[i] == hi[i] ? searchsortedfirst(support, lo[i]) - 1 : searchsortedlast(support, lo[i])
        b = isfinite(hi[i]) ? searchsortedlast(support, hi[i]) : 0
        c = searchsortedlast(support, entry[i])
        key = (searchsortedlast(support, cross[i]), a, b, c)
        counts[key] = get(counts, key, 0) + 1
    end
    return (
        masses = length(support),
        lower = left,
        upper = support,
        groups = [(s = k[1], a = k[2], b = k[3], c = k[4], n = v) for (k, v) in counts],
    )
end

# Sum of the intervention-hazard masses (after the first `s`) in `lo`..`hi`.
_treated(cumulative, lo, hi, s) = cumulative[max(hi, s) + 1] - cumulative[max(lo, s) + 1]

# Hazard of `lo`..`hi` with ratio `r` on the masses after the first `s`.
_hazard(cumulative, lo, hi, s, r) =
    cumulative[min(hi, s) + 1] - cumulative[min(lo, s) + 1] + r * _treated(cumulative, lo, hi, s)

# The log likelihood of one stratum with its gradient in the baseline masses.
# The gradient adds a constant over a range of masses for each group, with the
# hazard ratio on those after the crossover, accumulated as differences.
function _mass_derivatives(h, groups, risk)
    m = length(h)
    cumulative = [0.0; cumsum(h)]
    ll = 0.0
    change = zeros(m + 1)
    # Adds `value` to the masses after the first `lo` and up to the first `hi`
    # that have the control hazard, and `risk * value` to those that do not.
    function add!(lo, hi, s, value)
        change[min(lo, s) + 1] += value
        change[min(hi, s) + 1] -= value
        change[max(lo, s) + 1] += risk * value
        return change[max(hi, s) + 1] -= risk * value
    end
    for g in groups
        ll -= g.n * _hazard(cumulative, g.c, g.a, g.s, risk)
        add!(g.c, g.a, g.s, -g.n)
        g.b > 0 || continue
        delta = _hazard(cumulative, g.a, g.b, g.s, risk)
        ll += g.n * log(-expm1(-delta))
        add!(g.a, g.b, g.s, g.n / expm1(delta))
    end
    return ll, cumsum(change)[1:m]
end
