# Per-person draws come from a generator of their own, keyed by one seed drawn
# from the generator of the caller, the id of the person or unit and the
# purpose of the draw. A change that alters how many numbers one person uses
# then leaves the draws of everyone else as they were.

_stream_seed(rng::AbstractRNG) = rand(rng, UInt64)

# The generator for the draws of `purpose` for the person or unit `id`. The
# key is mixed by hand and the state of the `Xoshiro` set directly: `Base.hash`
# and the seeding of a `Xoshiro` from an integer may change between Julia
# versions.
function _stream(seed::UInt64, id, purpose::Symbol)
    state = _splitmix(seed ⊻ _splitmix(_key_word(id) ⊻ _splitmix(_key_word(purpose))))
    words = ntuple(_ -> (state = _splitmix(state)), 4)
    return Xoshiro(words...)
end

_key_word(id::Integer) = id % UInt64
_key_word(id) = _fnv1a(string(id))

function _fnv1a(s::AbstractString)
    h = 0xcbf29ce484222325
    for byte in codeunits(s)
        h = (h ⊻ byte) * 0x00000100000001b3
    end
    return h
end

function _splitmix(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end
