# Reference values for the interval-censored Cox model with late entry inside
# the innermost intervals: five data sets of 40 to 150 people with their own
# test times and many entering late. In the third and fourth, the masses that
# a late entry separates are linear combinations of others without any two
# being covered by the same intervals with an event. In the fifth, the last
# event interval ends after every censoring time, and its mass has no finite
# maximum. The likelihood is maximised directly over the log
# hazard ratio and log masses at every distinct time, with BFGS from two
# starts. Run from this folder with `Rscript interval_cox_late_entry_reference.R`;
# it rewrites the reference CSV.
all <- read.csv("interval_cox_late_entry_data.csv")
all$upper <- as.numeric(all$upper)
all$upper[is.na(all$upper)] <- Inf
result <- data.frame()
for (k in sort(unique(all$dataset))) {
  data <- all[all$dataset == k, ]
  points <- sort(unique(c(data$entry, data$lower, data$upper[is.finite(data$upper)])))
  points <- points[points > 0]
  x <- as.numeric(data$arm == "intervention")
  cum <- function(mass, t) { cm <- c(0, cumsum(mass)); cm[findInterval(t, points) + 1] }
  cumleft <- function(mass, t) { cm <- c(0, cumsum(mass)); cm[findInterval(t, points, left.open = TRUE) + 1] }
  exact <- data$lower == data$upper
  loglik <- function(par) {
    r <- exp(par[1] * x); mass <- exp(par[-1])
    al <- ifelse(exact, exp(-r * cumleft(mass, data$lower)), exp(-r * cum(mass, data$lower)))
    au <- ifelse(is.finite(data$upper), exp(-r * cum(mass, pmin(data$upper, max(points)))), 0)
    sum(log(al - au) + r * cum(mass, data$entry))
  }
  best <- NULL
  for (start in c(log(0.01), log(0.001))) {
    fit <- optim(c(0, rep(start, length(points))), loglik, method = "BFGS",
      control = list(fnscale = -1, reltol = 1e-14, maxit = 20000))
    if (is.null(best) || fit$value > best$value) best <- fit
  }
  result <- rbind(result, data.frame(dataset = k, coef = best$par[1], loglik = best$value))
}
write.csv(result, "interval_cox_late_entry_reference.csv", row.names = FALSE)
