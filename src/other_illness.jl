"""
    AbstractOtherIllness

Supertype of the illness from causes other than the infection under study. In
a test-negative study it tests negative. A new kind subtypes it and adds
a method of [`other_illness_times`](@ref).
"""
abstract type AbstractOtherIllness end

"""
    other_illness_times(illness, rng, person, vaccinated, start, stop) -> Vector

Draw the times of the illnesses of one person from the other causes of
`illness` between `start` and `stop`. `vaccinated` is `true` for a vaccinated
person and `person` is their row in the table given to `test_negative_data`.
Every [`AbstractOtherIllness`](@ref) defines this method.
"""
function other_illness_times end

"""
    other_illness_episodes(illness, rng, person, vaccinated, start, stop) -> Vector

Draw the illnesses of one person from the other causes of `illness` as
`(onset, recovery)` pairs, each overlapping the time from `start` to `stop`.
The arguments are those of [`other_illness_times`](@ref). The default takes
each time that `other_illness_times` draws as an illness that ends at its
onset. An illness that lasts, such as [`EpisodicIllness`](@ref), defines this
method, which [`DailyTesting`](@ref) reads. A recovery must not be `NaN`:
[`DailyTesting`](@ref) stops with an error on one.
"""
other_illness_episodes(illness, rng, person, vaccinated, start, stop) =
    [(t, t) for t in other_illness_times(illness, rng, person, vaccinated, start, stop)]

# A hazard given for each day. A constant hazard is kept as a `Float64` rate.
struct _DailyHazard
    # Element `d + 1` is the cumulative hazard at time `d`.
    cumulative::Vector{Float64}
end

_other_hazard(rate::Real) = (isfinite(rate) && rate >= 0) ? Float64(rate) :
    throw(ArgumentError("the hazard of other illness must be finite and not negative"))
function _other_hazard(hazard::AbstractVector{<:Real})
    all(h -> isfinite(h) && h >= 0, hazard) ||
        throw(ArgumentError("the hazard of other illness must be finite and not negative"))
    return _DailyHazard(cumsum([0.0; hazard]))
end

_cumulative_hazard(rate::Float64, t) = rate * max(t, 0.0)
function _cumulative_hazard(h::_DailyHazard, t)
    cumulative = h.cumulative
    t <= 0 && return 0.0
    t >= length(cumulative) - 1 && return cumulative[end]
    day = floor(Int, t)
    return cumulative[day + 1] + (t - day) * (cumulative[day + 2] - cumulative[day + 1])
end

# The time at which the cumulative hazard reaches `target`, or `NaN` if it
# never does.
_time_at(rate::Float64, target) = rate > 0 ? target / rate : NaN
function _time_at(h::_DailyHazard, target)
    cumulative = h.cumulative
    target > cumulative[end] && return NaN
    # The first time the cumulative hazard reaches `target`, so that days of
    # zero hazard are skipped.
    k = searchsortedfirst(cumulative, target)
    k == 1 && return 0.0
    return k - 2 + (target - cumulative[k - 1]) / (cumulative[k] - cumulative[k - 1])
end

_first_illness(hazard, rng) = _time_at(hazard, randexp(rng))

"""
    RecurrentIllness(hazard)

Illness from other causes that can occur any number of times in the same
person, at `hazard` per unit time. `hazard` is a constant rate, or the hazard
of each day from day 0, element `d + 1` for the day from time `d` to `d + 1`,
with no illness after the last day. [Lewnard2018](@citet) assume illness
of this kind at a constant rate.
"""
struct RecurrentIllness{H} <: AbstractOtherIllness
    hazard::H
end

function RecurrentIllness(hazard::Union{Real, AbstractVector{<:Real}})
    h = _other_hazard(hazard)
    return RecurrentIllness{typeof(h)}(h)
end

# Checks that `stop` suits the illness, before anything is drawn.
_check_stop(illness, stop) = nothing
_check_stop(illness::RecurrentIllness, stop) = _cumulative_hazard(illness.hazard, stop) == Inf &&
    throw(ArgumentError("RecurrentIllness at a positive constant rate needs a finite `stop`: the number of its illnesses has no limit"))

function other_illness_times(illness::RecurrentIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    low, high = _cumulative_hazard(illness.hazard, start), _cumulative_hazard(illness.hazard, stop)
    _check_stop(illness, stop)
    high > low || return Float64[]
    n = rand(rng, Poisson(high - low))
    return sort!([_time_at(illness.hazard, low + (high - low) * rand(rng)) for _ in 1:n])
end

"""
    ImmunisingIllness(hazard)

Illness from other causes that occurs at most once in each person, at
`hazard` per unit time from time 0 until the first illness. The person is then
immune. `hazard` is given as for [`RecurrentIllness`](@ref). In their
Web Appendix 1, [Lewnard2018](@citet) show that the test-negative estimate is
the same as under recurrent illness.
"""
struct ImmunisingIllness{H} <: AbstractOtherIllness
    hazard::H
end

function ImmunisingIllness(hazard::Union{Real, AbstractVector{<:Real}})
    h = _other_hazard(hazard)
    return ImmunisingIllness{typeof(h)}(h)
end

function other_illness_times(illness::ImmunisingIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    t = _first_illness(illness.hazard, rng)
    return !isnan(t) && start <= t <= stop ? [t] : Float64[]
end

"""
    EpisodicIllness(rate, duration; ill_at_start = 0.0)

Illness from other causes that lasts and recurs. A person who is well falls
ill at `rate` per unit time and is well again `duration` later, a number or
a distribution drawn for each illness. Each person is ill at time 0 with
probability `ill_at_start`, for a new draw of `duration`. Over long follow-up
the share of people who are ill approaches `rate * d / (1 + rate * d)` for a
mean duration `d`. With a positive `rate`, [`test_negative_data`](@ref) needs
a finite `stop`.
"""
struct EpisodicIllness{D} <: AbstractOtherIllness
    rate::Float64
    duration::D
    ill_at_start::Float64
    function EpisodicIllness(rate::Real, duration; ill_at_start::Real = 0.0)
        (isfinite(rate) && rate >= 0) ||
            throw(ArgumentError("the rate of other illness must be finite and not negative"))
        0 <= ill_at_start <= 1 || throw(ArgumentError("ill_at_start must be between 0 and 1"))
        _check_duration(duration)
        return new{typeof(duration)}(Float64(rate), duration, Float64(ill_at_start))
    end
end

_check_duration(d::Real) = (isfinite(d) && d >= 0) ||
    throw(ArgumentError("the duration of other illness must be finite and not negative"))
_check_duration(d::UnivariateDistribution) = minimum(d) >= 0 ||
    throw(ArgumentError("the duration of other illness must not be negative"))
_check_duration(d) = throw(ArgumentError("the duration of other illness must be a number or a distribution"))

_draw_duration(d::Real, rng) = Float64(d)
_draw_duration(d::UnivariateDistribution, rng) = Float64(rand(rng, d))

_check_stop(illness::EpisodicIllness, stop) = illness.rate > 0 && !isfinite(stop) && throw(
    ArgumentError("EpisodicIllness with a positive rate needs a finite `stop`: its illnesses recur without end")
)

function other_illness_episodes(illness::EpisodicIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real)
    _check_stop(illness, stop)
    episodes = Tuple{Float64, Float64}[]
    onset = rand(rng) < illness.ill_at_start ? 0.0 : _next_onset(illness, rng, 0.0)
    while isfinite(onset) && onset <= stop
        recovery = onset + _draw_duration(illness.duration, rng)
        recovery >= start && push!(episodes, (onset, recovery))
        onset = _next_onset(illness, rng, recovery)
    end
    return episodes
end

_next_onset(illness::EpisodicIllness, rng, well_from) =
    illness.rate > 0 ? well_from + randexp(rng) / illness.rate : Inf

other_illness_times(illness::EpisodicIllness, rng::AbstractRNG, person, vaccinated::Bool, start::Real, stop::Real) =
    [onset for (onset, _) in other_illness_episodes(illness, rng, person, vaccinated, start, stop) if onset >= start]

_other_illness(rate::Real) = RecurrentIllness(rate)
_other_illness(illness::AbstractOtherIllness) = illness
