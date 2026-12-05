# Reference values for Cox models with delayed entry (counting-process data),
# from R's survival package. Run from this folder with
# `Rscript cox_entry_reference.R`; it rewrites the two CSV files.
library(survival)
set.seed(20261206)
k <- 30
step <- sample(rep(1:5, length.out = k))
rows <- list()
for (cluster in 1:k) {
  hazard <- 0.02 * rgamma(1, 4, 4)
  for (i in 1:20) {
    switch_time <- 10 * step[cluster]
    # Exposure before and after the cluster switches to the vaccine.
    t1 <- rexp(1, hazard)
    if (t1 <= switch_time) {
      rows[[length(rows) + 1]] <- data.frame(entry = 0, time = ceiling(t1), event = 1,
        arm = "control", cluster = cluster, stratum = (cluster - 1) %/% 10 + 1)
    } else {
      rows[[length(rows) + 1]] <- data.frame(entry = 0, time = switch_time, event = 0,
        arm = "control", cluster = cluster, stratum = (cluster - 1) %/% 10 + 1)
      t2 <- switch_time + rexp(1, 0.4 * hazard)
      rows[[length(rows) + 1]] <- data.frame(entry = switch_time, time = min(ceiling(t2), 60),
        event = as.integer(t2 <= 60), arm = "intervention", cluster = cluster,
        stratum = (cluster - 1) %/% 10 + 1)
    }
  }
}
data <- do.call(rbind, rows)
write.csv(data, "cox_entry_data.csv", row.names = FALSE)
fits <- list(
  plain = coxph(Surv(entry, time, event) ~ I(arm == "intervention"), data, ties = "breslow"),
  strata = coxph(Surv(entry, time, event) ~ I(arm == "intervention") + strata(stratum), data,
    ties = "breslow"),
  both = coxph(Surv(entry, time, event) ~ I(arm == "intervention") + strata(stratum), data,
    ties = "breslow", cluster = cluster)
)
out <- data.frame(
  fit = names(fits),
  coef = sapply(fits, function(f) unname(coef(f))),
  se = sapply(fits, function(f) unname(sqrt(diag(vcov(f)))))
)
write.csv(out, "cox_entry_reference.csv", row.names = FALSE)
