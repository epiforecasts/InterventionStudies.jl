# Reference values for the interval-censored Cox model on data from common
# test times, as `serology_data` gives them. With every interval between two
# of the tests, the model is a binomial GLM with a complementary log-log link
# on one row per person and test interval, with one intercept per interval.
# Run from this folder with `Rscript interval_cox_grouped_reference.R`; it
# rewrites the two CSV files.
set.seed(20261211)
n <- 400
tests <- c(0, 50, 100, 150)
arm <- rep(c(1, 0), length.out = n)
t <- rexp(n, ifelse(arm == 1, 0.4, 1) * 0.005)
period <- findInterval(t, tests, left.open = TRUE)
lower <- ifelse(t > 150, 150, tests[pmin(period, 3)])
upper <- ifelse(t > 150, Inf, tests[pmin(period, 3) + 1])
data <- data.frame(arm = ifelse(arm == 1, "intervention", "control"), lower, upper)
write.csv(data, "interval_cox_grouped_data.csv", row.names = FALSE)
rows <- do.call(rbind, lapply(seq_len(n), function(i) {
  last <- if (is.infinite(upper[i])) 3 else match(upper[i], tests) - 1
  data.frame(x = arm[i], period = factor(seq_len(last), levels = 1:3),
    y = c(rep(0, last - 1), as.numeric(is.finite(upper[i]))))
}))
fit <- glm(y ~ 0 + period + x, family = binomial("cloglog"), data = rows,
  control = glm.control(epsilon = 1e-12, maxit = 100))
write.csv(data.frame(coef = unname(coef(fit)["x"]), se = sqrt(vcov(fit)["x", "x"])),
  "interval_cox_grouped_reference.csv", row.names = FALSE)
