struct VaccineSensitiveIllness <: AbstractOtherIllness
    rate::Float64
    vaccinated_rate::Float64
end

function InterventionStudies.other_illness_times(
        illness::VaccineSensitiveIllness, rng, person, vaccinated, start, end_of_follow_up
    )
    rate = vaccinated ? illness.vaccinated_rate : illness.rate
    times = Float64[]
    t = start + randexp(rng) / rate
    while t <= end_of_follow_up
        push!(times, t)
        t += randexp(rng) / rate
    end
    return times
end
