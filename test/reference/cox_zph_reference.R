# Reference values for the test of proportional hazards, from cox.zph of R's
# survival package (version 3.0 or later, whose test uses the full information
# matrix). Run from this folder with `Rscript cox_zph_reference.R`; it rewrites
# cox_zph_data.csv and cox_zph_reference.csv, and reads the data of the other
# Cox reference files.
library(survival)
set.seed(20261217)
# Efficacy that wanes over follow-up, so the hazards are not proportional, with
# event times rounded to whole days to give ties.
n <- 400
stratum <- rep(1:2, each = n / 2)
arm <- rep(c(0, 1), n / 2)
hazard <- 0.05 * c(1, 1.6)[stratum]
waning <- function(t) 1 - 0.8 * exp(-t / 10)
# Inverse of the cumulative hazard of the intervention arm, found numerically.
draw <- function(rate, intervention) {
  target <- rexp(1)
  cumulative <- function(t) {
    if (intervention) rate * (t - 8 * (1 - exp(-t / 10))) else rate * t
  }
  if (cumulative(40) < target) return(Inf)
  uniroot(function(t) cumulative(t) - target, c(0, 40))$root
}
t <- mapply(draw, hazard, arm == 1)
time <- pmin(ceiling(t), 40)
event <- as.integer(t <= 40)
data <- data.frame(arm = ifelse(arm == 1, "intervention", "control"), time, event,
  stratum)
write.csv(data, "cox_zph_data.csv", row.names = FALSE)

cox <- read.csv("cox_data.csv")
entry <- read.csv("cox_entry_data.csv")
fits <- list(
  waning = coxph(Surv(time, event) ~ I(arm == "intervention"), data, ties = "breslow"),
  waning_strata = coxph(Surv(time, event) ~ I(arm == "intervention") + strata(stratum),
    data, ties = "breslow"),
  plain = coxph(Surv(time, event) ~ I(arm == "intervention"), cox, ties = "breslow"),
  strata = coxph(Surv(time, event) ~ I(arm == "intervention") + strata(stratum), cox,
    ties = "breslow"),
  entry = coxph(Surv(entry, time, event) ~ I(arm == "intervention"), entry,
    ties = "breslow"),
  entry_strata = coxph(Surv(entry, time, event) ~ I(arm == "intervention") +
    strata(stratum), entry, ties = "breslow")
)
rows <- list()
for (name in names(fits)) {
  for (transform in c("km", "rank", "identity", "log")) {
    test <- cox.zph(fits[[name]], transform = transform)$table["GLOBAL", ]
    rows[[length(rows) + 1]] <- data.frame(fit = name, transform = transform,
      coef = unname(coef(fits[[name]])), chisq = test[["chisq"]], df = test[["df"]],
      p = test[["p"]])
  }
}
out <- do.call(rbind, rows)
# The log transform is undefined for the events at time zero in cox_data.csv.
out <- out[!is.na(out$chisq), ]
write.csv(out, "cox_zph_reference.csv", row.names = FALSE)
