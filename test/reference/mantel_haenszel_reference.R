# Reference values for the Mantel-Haenszel test, from R's mantelhaen.test. Run
# from this folder with `Rscript mantel_haenszel_reference.R`; it rewrites the CSV file.
# Rows are strata; columns are vaccinated test-positive, vaccinated test-negative,
# unvaccinated test-positive and unvaccinated test-negative.
counts <- data.frame(
  stratum = 1:4,
  a = c(12, 30, 25, 8), b = c(60, 110, 70, 20),
  c = c(40, 55, 35, 15), d = c(90, 120, 60, 18)
)
tab <- array(unlist(lapply(seq_len(nrow(counts)), function(i)
  with(counts[i, ], c(a, c, b, d)))), dim = c(2, 2, nrow(counts)))
fit <- mantelhaen.test(tab, correct = FALSE)
out <- data.frame(
  odds_ratio = unname(fit$estimate),
  lower = fit$conf.int[1], upper = fit$conf.int[2]
)
write.csv(counts, "mantel_haenszel_data.csv", row.names = FALSE)
write.csv(out, "mantel_haenszel_reference.csv", row.names = FALSE)
