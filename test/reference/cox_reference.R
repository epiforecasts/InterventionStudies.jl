# Reference values for the Cox tests, from R's survival package. Run from this
# folder with `Rscript cox_reference.R`; it rewrites the two CSV files.
library(survival)
set.seed(20261205)
n <- 400
cluster <- rep(1:40, each = 10)
stratum <- (cluster - 1) %/% 10 + 1
arm <- rep(rbinom(40, 1, 0.5), each = 10)
frailty <- rep(rgamma(40, shape = 2, rate = 2), each = 10)
hazard <- 0.05 * c(1, 1.5, 0.7, 2)[stratum] * frailty * ifelse(arm == 1, 0.4, 1)
t <- rexp(n, hazard)
time <- pmin(round(t), 30)
event <- as.integer(t <= 30)
data <- data.frame(arm = ifelse(arm == 1, "intervention", "control"), time, event,
  stratum, cluster)
write.csv(data, "cox_data.csv", row.names = FALSE)
fits <- list(
  plain = coxph(Surv(time, event) ~ I(arm == "intervention"), data, ties = "breslow"),
  strata = coxph(Surv(time, event) ~ I(arm == "intervention") + strata(stratum), data,
    ties = "breslow"),
  cluster = coxph(Surv(time, event) ~ I(arm == "intervention"), data, ties = "breslow",
    cluster = cluster),
  both = coxph(Surv(time, event) ~ I(arm == "intervention") + strata(stratum), data,
    ties = "breslow", cluster = cluster)
)
out <- data.frame(
  fit = names(fits),
  coef = sapply(fits, function(f) unname(coef(f))),
  se = sapply(fits, function(f) unname(sqrt(diag(vcov(f)))))
)
write.csv(out, "cox_reference.csv", row.names = FALSE)
