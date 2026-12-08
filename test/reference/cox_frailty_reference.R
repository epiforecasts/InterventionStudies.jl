# Reference values for Cox models with a log-normal frailty, from R's coxme
# package, on the data of the other Cox references. Run from this folder with
# `Rscript cox_frailty_reference.R`; it rewrites cox_frailty_reference.csv.
library(survival)
library(coxme)
data <- read.csv("cox_data.csv")
entry <- read.csv("cox_entry_data.csv")
control <- coxme.control(iter.max = 100, inner.iter = 100, toler.chol = 1e-12)
fit <- function(formula, d) coxme(formula, d, ties = "breslow", control = control)
fits <- list(
  frailty = fit(Surv(time, event) ~ I(arm == "intervention") + (1 | cluster), data),
  frailty_strata = fit(
    Surv(time, event) ~ I(arm == "intervention") + strata(stratum) + (1 | cluster), data),
  frailty_entry = fit(
    Surv(entry, time, event) ~ I(arm == "intervention") + (1 | cluster), entry)
)
out <- data.frame(
  fit = names(fits),
  coef = sapply(fits, function(f) unname(fixef(f))),
  se = sapply(fits, function(f) unname(sqrt(diag(as.matrix(vcov(f)))))),
  variance = sapply(fits, function(f) unname(VarCorr(f)$cluster)),
  loglik = sapply(fits, function(f) unname(f$loglik["Integrated"]))
)
write.csv(out, "cox_frailty_reference.csv", row.names = FALSE)
