# Reference values for the interval-censored Cox model with entries inside the
# innermost intervals of Turnbull. The likelihood is maximised directly over
# the log hazard ratio and baseline masses at every distinct time in the data,
# with optim. Run from this folder with `Rscript interval_cox_entry_reference.R`;
# it rewrites the two CSV files.
rows <- function(arm, n, entry, lower, upper) {
  data.frame(arm = rep(arm, n), entry = entry, lower = lower, upper = upper)
}
data <- rbind(
  rows("control", 20, 0, 0, 10), rows("control", 20, 5, 30, Inf),
  rows("control", 20, 0, 30, Inf), rows("control", 10, 5, 10, 20),
  rows("intervention", 10, 0, 0, 10), rows("intervention", 20, 5, 30, Inf),
  rows("intervention", 30, 0, 30, Inf), rows("intervention", 5, 5, 10, 20)
)
write.csv(data, "interval_cox_entry_data.csv", row.names = FALSE)
points <- sort(unique(c(data$entry, data$lower, data$upper[is.finite(data$upper)])))
points <- points[points > 0]
x <- as.numeric(data$arm == "intervention")
loglik <- function(par) {
  beta <- par[1]
  mass <- exp(par[-1])
  cumulative <- function(t) sapply(t, function(s) sum(mass[points <= s]))
  r <- exp(beta * x)
  at_lower <- exp(-r * cumulative(data$lower))
  at_upper <- ifelse(is.finite(data$upper), exp(-r * cumulative(pmin(data$upper, max(points)))), 0)
  sum(log(at_lower - at_upper) + r * cumulative(data$entry))
}
fit <- optim(c(0, rep(log(0.01), length(points))), loglik, method = "BFGS",
  control = list(fnscale = -1, reltol = 1e-14, maxit = 10000))
write.csv(data.frame(coef = fit$par[1], loglik = fit$value), "interval_cox_entry_reference.csv", row.names = FALSE)
