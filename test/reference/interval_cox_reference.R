# Reference values for the interval-censored Cox tests, from ic_sp of the R
# package icenReg. Run from this folder with `Rscript interval_cox_reference.R`;
# it rewrites the two CSV files. No two endpoints coincide, so whether icenReg
# reads an interval as open or closed does not matter.
library(icenReg)
set.seed(20261210)
n <- 300
arm <- rep(c(1, 0), length.out = n)
t <- rexp(n, ifelse(arm == 1, 0.4, 1) * 0.08)
observed <- runif(n) < 0.3
first_test <- runif(n, 2, 8)
second_test <- first_test + runif(n, 4, 8)
end <- runif(n, 14, 16)
lower <- ifelse(t > end, end,
  ifelse(observed, t, ifelse(t <= first_test, 0, ifelse(t <= second_test, first_test, second_test))))
upper <- ifelse(t > end, Inf,
  ifelse(observed, t, ifelse(t <= first_test, first_test, ifelse(t <= second_test, second_test, end))))
data <- data.frame(arm = ifelse(arm == 1, "intervention", "control"), lower, upper)
write.csv(data, "interval_cox_data.csv", row.names = FALSE)
fit <- ic_sp(cbind(lower, upper) ~ I(arm == "intervention"), data = data, model = "ph",
  bs_samples = 0, controls = makeCtrls_icsp(regStart = 0, maxIter = 100000))
write.csv(data.frame(coef = unname(coef(fit))), "interval_cox_reference.csv", row.names = FALSE)
