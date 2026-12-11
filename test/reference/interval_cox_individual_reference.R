# Reference value for the interval-censored Cox model on 3000 people with their
# own test times and administrative censoring, from ic_sp of the R package
# icenReg. The data are a case on which the line search over the baseline once
# stepped to an interval with no mass. Run from this folder with
# `Rscript interval_cox_individual_reference.R`; it rewrites the reference CSV.
library(icenReg)
data <- read.csv("interval_cox_individual_data.csv")
data$upper[!is.finite(data$upper)] <- Inf
fit <- ic_sp(cbind(lower, upper) ~ I(arm == "intervention"), data = data, model = "ph",
  bs_samples = 0, controls = makeCtrls_icsp(regStart = 0, maxIter = 100000))
write.csv(data.frame(coef = unname(coef(fit))), "interval_cox_individual_reference.csv", row.names = FALSE)
