# Illness from other causes written outside InterventionStudies, through its
# public interface only: a constant rate that is lower in vaccinated people.
struct VaccineSensitiveIllness <: AbstractOtherIllness
    rate::Float64
    vaccinated_rate::Float64
end

function InterventionStudies.other_illness_times(
        illness::VaccineSensitiveIllness, rng, person, vaccinated, start, stop
    )
    rate = vaccinated ? illness.vaccinated_rate : illness.rate
    times = Float64[]
    t = start + randexp(rng) / rate
    while t <= stop
        push!(times, t)
        t += randexp(rng) / rate
    end
    return times
end
