# Reference values for Cox models with a gamma frailty, from R's survival
# package, on the data of the other Cox references. Run from this folder with
# `Rscript cox_gamma_frailty_reference.R`; it rewrites
# cox_gamma_frailty_reference.csv.
library(survival)
data <- read.csv("cox_data.csv")
entry <- read.csv("cox_entry_data.csv")
gamma <- function(cluster) frailty(cluster, distribution = "gamma", eps = 1e-10)
control <- coxph.control(eps = 1e-10, iter.max = 100, outer.max = 100)
fit <- function(formula, d) coxph(formula, d, ties = "breslow", control = control)
fits <- list(
  frailty = fit(Surv(time, event) ~ I(arm == "intervention") + gamma(cluster), data),
  frailty_strata = fit(
    Surv(time, event) ~ I(arm == "intervention") + strata(stratum) + gamma(cluster), data),
  frailty_entry = fit(
    Surv(entry, time, event) ~ I(arm == "intervention") + gamma(cluster), entry)
)
out <- data.frame(
  fit = names(fits),
  coef = sapply(fits, function(f) unname(coef(f)[1])),
  se = sapply(fits, function(f) sqrt(f$var[1, 1])),
  variance = sapply(fits, function(f) f$history[[1]]$theta),
  loglik = sapply(fits, function(f) f$history[[1]]$c.loglik)
)
write.csv(out, "cox_gamma_frailty_reference.csv", row.names = FALSE)
