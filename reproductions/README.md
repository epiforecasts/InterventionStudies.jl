# Reproductions

Published simulation studies of outbreak trials, rerun with this package and EpiBranch.jl. Each script states the model as the paper gives it and every place where it differs. Run a script from this folder with `julia --project=../test <script>`.

## Hitchings, Grais and Lipsitch (2017): ring vaccination trial

`hitchings2017.jl` reruns the baseline scenario of the paper (PLoS Negl Trop Dis 11(3): e0005470): rings of 50 people around a detected case, randomised to vaccination on day 1 or day 22 after enrolment, with a leaky vaccine of efficacy 0.7 and cases counted by symptom onset from day 16 to day 37.

| Quantity | Paper | Here |
|---|---|---|
| Estimate of efficacy | 0.698 (average) | 0.692 (median of 200 trials) |
| 95% interval | (0.285, 0.872), average | (0.391, 0.848), median, cluster-level analysis |
| Rings per arm for 80% power | 89 | 115 |
| Risk in the counting window, delayed arm | 1.33% (published code, 3,000 rings) | 0.99% |
| Risk in the counting window, immediate arm | 0.45% (published code, 3,000 rings) | 0.31% |

The estimate of efficacy agrees. The risks, and with them the sample size, are lower here because the published code enrols a ring at the first detection of any of its cases, while the paper's S1 Appendix, followed here, discards rings whose index case is never detected. In the published code a ring starts with 0.87 people exposed or infectious on average, against 0.64 here. With 115 rings per arm the cluster-level analysis detected the effect in 92.5% of trials, more than the 80% the sample size formula targets.
