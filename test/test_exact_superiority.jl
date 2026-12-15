using Distributions

# The deaths in the control arm from which the intervention arm is declared
# superior, for each number of deaths in the intervention arm, with `n` in
# each arm; `nothing` where no number is enough.
function superiority_boundary(n, threshold)
    return map(0:n) do deaths
        findfirst(c -> probability_of_superiority(ArmCounts(deaths, n, c, n)) >= threshold, 0:n)
    end
end

@testset "posterior probability of superiority" begin
    # The value Proschan, Dodd and Price (2016) give for no deaths among six
    # in one arm and six among six in the other.
    @test probability_of_superiority(ArmCounts(0, 6, 6, 6)) ≈ 0.9997 atol = 5.0e-5
    @test probability_of_superiority(ArmCounts(3, 10, 3, 10)) ≈ 0.5
    @test probability_of_superiority(ArmCounts(2, 9, 7, 12)) ≈
        1 - probability_of_superiority(ArmCounts(7, 12, 2, 9))

    # Theorem 1 of the same paper: one minus the one-sided p-value of Fisher's
    # exact test after adding a survivor to the intervention arm and a death to
    # the control arm.
    for (x_a, n_a, x_b, n_b) in ((0, 6, 6, 6), (2, 9, 9, 9), (3, 12, 7, 11), (40, 100, 55, 100))
        deaths, survivors = x_a + x_b + 1, n_a + n_b - x_a - x_b + 1
        fisher = cdf(Hypergeometric(deaths, survivors, n_a + 1), x_a)
        @test probability_of_superiority(ArmCounts(x_a, n_a, x_b, n_b)) ≈ 1 - fisher
    end

    # A prior of more weight, against the integral over the two posteriors.
    prior = (2, 3)
    a, b = Beta(2 + 4, 3 + 6), Beta(2 + 8, 3 + 7)
    grid = range(0, 1; length = 20_001)
    integral = sum(pdf.(a, grid) .* ccdf.(b, grid)) * step(grid)
    @test probability_of_superiority(ArmCounts(4, 10, 8, 15); prior) ≈ integral atol = 1.0e-6
    @test_throws ArgumentError probability_of_superiority(ArmCounts(4, 10, 8, 15); prior = (0, 1))

    # Table 1 of the paper: the fewest deaths in the control arm that declare
    # the other arm superior at a posterior probability of 99.9%, for 6 to 12
    # patients in each arm.
    table = Dict(
        6 => [6], 7 => [6, 7], 8 => [7, 8], 9 => [7, 8, 9], 10 => [7, 8, 9, 10],
        11 => [7, 9, 10, 11, 11], 12 => [7, 9, 10, 11, 12, 12]
    )
    for (n, expected) in table
        boundary = superiority_boundary(n, 0.999)
        @test boundary[1:length(expected)] .- 1 == expected
        @test all(isnothing, boundary[(length(expected) + 1):end])
    end

    # Large trials, where the beta functions are differences of large
    # log-gamma values: equal arms give one half exactly, and the probability
    # stays in [0, 1].
    @test probability_of_superiority(ArmCounts(5000, 10^7, 5000, 10^7)) ≈ 0.5 atol = 1.0e-10
    @test probability_of_superiority(ArmCounts(40000, 10^6, 40000, 10^6)) ≈ 0.5 atol = 1.0e-10
    @test probability_of_superiority(ArmCounts(40000, 10^6, 42000, 10^6)) <= 1
end
