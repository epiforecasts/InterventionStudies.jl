"""
    probability_of_superiority(counts::ArmCounts; prior = (1, 1))

The posterior probability that the risk of a case is lower in the
intervention arm than in the control arm, computed exactly from the cases and
participants of each arm, with independent beta priors on the two risks.
`prior` holds the two parameters of the beta prior as whole numbers: the
cases and the non-cases it adds to those observed in each arm. The default is
the uniform prior, with which Proschan, Dodd and Price (2016) monitor a trial
by stopping once this probability reaches a threshold.

The posterior of each risk is a beta distribution, and the probability is a
finite sum of beta functions. With the uniform prior it is the value that
`probability_of_superiority(rng, summary; outcome = BinaryOutcome())`
estimates from posterior draws.
"""
function probability_of_superiority(
        counts::ArmCounts; prior::Tuple{Integer, Integer} = (1, 1)
    )
    all(>(0), prior) || throw(ArgumentError("the parameters of the prior must be positive"))
    a = prior[1] + counts.cases_intervention
    b = prior[2] + counts.n_intervention - counts.cases_intervention
    c = prior[1] + counts.cases_control
    d = prior[2] + counts.n_control - counts.cases_control
    return sum(
        exp(_logbeta(a + i, b + d) - log(d + i) - _logbeta(1 + i, d) - _logbeta(a, b))
            for i in 0:(c - 1)
    )
end

_logbeta(a, b) = loggamma(a) + loggamma(b) - loggamma(a + b)
