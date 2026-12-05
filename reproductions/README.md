# Reproductions

Published simulation studies of outbreak trials, rerun with this package and EpiBranch.jl. Each script states the model as the paper gives it and every place where it differs. Run a script from this folder with `julia --project=../test <script>`.

## Hitchings, Grais and Lipsitch (2017): ring vaccination trial

`hitchings2017.jl` reruns the baseline scenario of the paper (PLoS Negl Trop Dis 11(3): e0005470): rings of 50 people around a detected case, randomised to vaccination on day 1 or day 22 after enrolment, with a leaky vaccine of efficacy 0.7 and cases counted by symptom onset from day 16 to day 37. Each ring is a household in an EpiBranch `HouseholdProcess`, enrolled when its first case is detected, with its members found by tracing that case. The published code also enrols a ring at its first detection; the S1 Appendix of the paper enrols it only when the index case is detected.

| Quantity | Paper | Here |
|---|---|---|
| Estimate of efficacy | 0.698 (average) | 0.644 (median of 200 trials; quartiles 0.557 and 0.705) |
| 95% interval | (0.285, 0.872), average | (0.336, 0.812), median bounds, cluster-level analysis |
| Rings per arm for 80% power | 89 | 115 |
| Risk in the counting window, delayed arm | 1.33% (published code, 3,000 rings) | 1.53% |
| Risk in the counting window, immediate arm | 0.45% (published code, 3,000 rings) | 0.54% |

The risks are close to those of the published code. One minus their ratio is 0.66 for the published code and 0.65 here, both below the average of 0.698 that the paper reports. With 115 rings per arm the cluster-level analysis detected the effect in 85% of trials, more than the 80% the sample size formula targets.

## Bellan et al. (2015): false positives in stepped-wedge trials

`stepped_wedge_false_positives.jl` checks a finding of Bellan et al. (2015, Lancet Infect Dis 15: 703-10): analysed with a Cox model, stepped-wedge trials had false-positive rates up to 0.09 when the trend in risk differed between clusters, while permutation tests kept the nominal rate. Their model of cluster hazards projected from Sierra Leone incidence is not rebuilt. Here 20 communities of 500 people each have their own epidemic, and the vaccine has no effect. Over 200 trials, a Cox model on calendar time with cluster-robust errors gave a false-positive rate of 0.135. A permutation test with 99 permutations gave 0.045.

## Madewell et al. (2021): number of trial sites

`madewell2021_sites.jl` checks a finding of Madewell et al. (2021, Clin Trials 18: 630-638): with 15,000 participants split equally among the sites forecast to have the highest incidence, the probability that a trial gets at least 60 cases in a year was highest at about 8 to 11 sites. Their GLEAM epidemics at 100 sites are not rebuilt. Here 30 communities of 5,000 people, with reproduction numbers from 0.8 to 1.8 and a little mixing between them, have epidemics that start at different times. Sites are ranked on 100 simulated epidemics and the trials are run in 200 others, starting on day 250 when most epidemics are waning.

| Sites | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|
| Probability of at least 60 cases | 0.41 | 0.41 | 0.57 | 0.64 | 0.62 | 0.59 | 0.54 | 0.48 | 0.41 | 0.32 |

The probability peaks at 6 to 8 sites. With fewer sites the trial depends on a few epidemics that may have ended; with more, participants go to sites with little transmission. In 22% of the simulations the epidemic never took off, and no number of sites does better than 0.78.
