# Reference values for conditional logistic regression, from the survival
# package in R. Run from this folder with `Rscript clogit_reference.R`; it rewrites
# the two CSV files.
library(survival)
set.seed(20261211)
rows <- list()
for (stratum in 1:40) {
  n <- sample(4:25, 1)
  age <- round(rnorm(n, 50, 15))
  vaccinated <- rbinom(n, 1, 0.5)
  positive <- rbinom(n, 1, plogis(-0.5 - 0.8 * vaccinated + 0.02 * (age - 50) + rnorm(1)))
  rows[[stratum]] <- data.frame(stratum = stratum, vaccinated = vaccinated,
    test_positive = positive, age = age)
}
# A stratum of only cases and one of only test-negatives hold no information.
rows[[41]] <- data.frame(stratum = 41, vaccinated = c(1, 0, 0), test_positive = c(1, 1, 1),
  age = c(40, 50, 60))
rows[[42]] <- data.frame(stratum = 42, vaccinated = c(1, 0, 1), test_positive = c(0, 0, 0),
  age = c(40, 50, 60))
data <- do.call(rbind, rows)
write.csv(data, "clogit_data.csv", row.names = FALSE)
fits <- list(
  plain = clogit(test_positive ~ vaccinated + strata(stratum), data, method = "exact"),
  adjusted = clogit(test_positive ~ vaccinated + age + strata(stratum), data, method = "exact")
)
out <- data.frame(
  fit = names(fits),
  coef = sapply(fits, function(f) unname(coef(f)[1])),
  se = sapply(fits, function(f) unname(sqrt(diag(vcov(f)))[1])),
  age_coef = c(NA, unname(coef(fits$adjusted)[2]))
)
write.csv(out, "clogit_reference.csv", row.names = FALSE)
