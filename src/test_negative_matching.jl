function _draw_rows(rng::AbstractRNG, rows::Vector{Int}, n::Integer)
    n >= 0 || throw(ArgumentError("the number of participants must not be negative"))
    return length(rows) <= n ? rows : rows[randperm(rng, length(rows))[1:n]]
end

"""
    sample_participants(rng, data; n_positive, n_negative,
                        test_positive = :test_positive)

Draw `n_positive` test-positive and `n_negative` test-negative rows of `data`
at random without replacement, or all of them where fewer exist. `data` is any
table Tables.jl reads, as [`test_negative_data`](@ref) returns it. The result
is a `DataFrame` of the drawn rows, in their original order.
"""
function sample_participants(
        rng::AbstractRNG, data; n_positive::Integer, n_negative::Integer,
        test_positive::Symbol = :test_positive
    )
    positive = collect(Bool, Tables.getcolumn(Tables.columns(data), test_positive))
    rows = sort!(
        vcat(
            _draw_rows(rng, findall(positive), n_positive),
            _draw_rows(rng, findall(.!positive), n_negative)
        )
    )
    return DataFrame(data)[rows, :]
end

# A total preorder on values of any type, for breaking ties between rows:
# values of a kind `isless` orders totally come first, kind by kind, and any
# other value is ordered by its `repr`. Comparing each kind apart keeps the
# order transitive in a column that mixes kinds.
function _tie_kind(value)
    value isa Union{Integer, AbstractFloat, Rational, AbstractIrrational} && return 1
    value isa AbstractChar && return 2
    value isa AbstractString && return 3
    value isa Symbol && return 4
    return 5
end

function _tie_cmp(a, b)
    kind_a, kind_b = _tie_kind(a), _tie_kind(b)
    kind_a == kind_b || return cmp(kind_a, kind_b)
    kind_a == 5 && return cmp(repr(a), repr(b))
    return isless(a, b) ? -1 : isless(b, a) ? 1 : 0
end

"""
    one_test_per_person(rng, data; person = :person, time = :time,
                        test_positive = :test_positive)

Keep one test of each person in `data`: their first positive test, or one of
their negative tests drawn at random if none is positive. A person who tests
negative and later positive is then a case. `data` is any table Tables.jl
reads, as [`test_negative_data`](@ref) returns it, and `person` names the
column that identifies each person, with none missing. The result is a
`DataFrame` of the kept rows, in their original order.

The negative test kept is drawn with a generator specific to the person. It does not depend on the order of the rows or on the tests of other people.
"""
function one_test_per_person(
        rng::AbstractRNG, data; person::Symbol = :person, time::Symbol = :time,
        test_positive::Symbol = :test_positive
    )
    columns = Tables.columns(data)
    ids = Tables.getcolumn(columns, person)
    any(ismissing, ids) &&
        throw(ArgumentError("the column named by `person` (`$person`) has missing values"))
    times = Tables.getcolumn(columns, time)
    positive = collect(Bool, Tables.getcolumn(columns, test_positive))
    values_of = [Tables.getcolumn(columns, name) for name in Tables.columnnames(columns)]
    function earlier(i, j)
        isless(times[i], times[j]) && return true
        isless(times[j], times[i]) && return false
        for column in values_of
            order = _tie_cmp(column[i], column[j])
            order == 0 || return order < 0
        end
        return false
    end
    first_positive = Dict{eltype(ids), Int}()
    negatives = Dict{eltype(ids), Vector{Int}}()
    for i in eachindex(positive)
        if positive[i]
            j = get(first_positive, ids[i], 0)
            (j == 0 || earlier(i, j)) && (first_positive[ids[i]] = i)
        else
            push!(get!(negatives, ids[i], Int[]), i)
        end
    end
    seed = _stream_seed(rng)
    rows = collect(values(first_positive))
    for (id, own) in negatives
        haskey(first_positive, id) && continue
        # In a total order of the rows, so that the test drawn does not depend
        # on the order of the rows.
        sort!(own; lt = earlier)
        push!(rows, own[rand(_stream(seed, id, :one_test), eachindex(own))])
    end
    return DataFrame(data)[sort!(rows), :]
end

"""
    match_test_negatives(rng, data; strata, ratio = 1, person = nothing,
                         time = nothing, test_positive = :test_positive)

Pair each test-positive row of `data` with up to `ratio` test-negative rows of
the same value of the column `strata`, each test-negative used at most once.
Cases and test-negatives are taken in random order. A case without a
test-negative is dropped, as are unused test-negatives. A case with fewer than
`ratio` available keeps those it has.

When the columns `person` and `time` are given, the test-negative of a person
is never paired with a later positive test of the same person.

Returns a `DataFrame` of the paired rows. Its column `matched_set` numbers the
matched sets, each listing its case first, and can serve as the strata of an
estimator.
"""
function match_test_negatives(
        rng::AbstractRNG, data; strata::Symbol, ratio::Integer = 1,
        person::Union{Nothing, Symbol} = nothing,
        time::Union{Nothing, Symbol} = nothing,
        test_positive::Symbol = :test_positive
    )
    ratio >= 1 || throw(ArgumentError("ratio must be at least 1"))
    (person === nothing) == (time === nothing) ||
        throw(ArgumentError("person and time are given together or not at all"))
    columns = Tables.columns(data)
    positive = collect(Bool, Tables.getcolumn(columns, test_positive))
    stratum_of = Tables.getcolumn(columns, strata)
    ids = person === nothing ? nothing : Tables.getcolumn(columns, person)
    times = time === nothing ? nothing : Tables.getcolumn(columns, time)

    negatives = Dict{Any, Vector{Int}}()
    for i in findall(.!positive)
        push!(get!(negatives, stratum_of[i], Int[]), i)
    end
    rows, sets = Int[], Int[]
    set = 0
    for case in findall(positive)[randperm(rng, count(positive))]
        pool = get(negatives, stratum_of[case], Int[])
        eligible = findall(pool) do j
            ids === nothing || !isequal(ids[j], ids[case]) || !(times[case] > times[j])
        end
        isempty(eligible) && continue
        chosen = eligible[randperm(rng, length(eligible))[1:min(ratio, length(eligible))]]
        set += 1
        append!(rows, case, pool[chosen])
        append!(sets, fill(set, 1 + length(chosen)))
        deleteat!(pool, sort!(chosen))
    end
    result = DataFrame(data)[rows, :]
    result.matched_set = sets
    return result
end
