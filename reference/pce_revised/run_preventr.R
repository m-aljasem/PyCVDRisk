# The revised PCE as implemented in the R package preventr (CRAN, 0.12.2; MIT), internal function pce_rev_model,
# on the comparison population. preventr rounds to 3 decimals via round_half_up(); that is replaced by identity,
# as in reference/prevent/run_reference.R, so answers compare at machine precision. Run from the repo root:
#   Rscript reference/pce_revised/run_preventr.R
suppressMessages(library(preventr))
stopifnot(as.character(packageVersion("preventr")) == "0.12.2")
assignInNamespace("round_half_up", function(x, digits = 0) x, "preventr")
fx <- "reference/pce_revised/fixtures"
p <- read.csv(file.path(fx, "patients.csv"))
risk <- mapply(function(age, female, black, dm, smk, tc, hdl, sbp, rx)
  preventr:::pce_rev_model(age, if (female == 1) "female" else "male", if (black == 1) "black" else "white",
                           dm, smk, tc, hdl, sbp, rx, quiet = TRUE),
  p$age, p$female, p$black, p$dm, p$cursmoke, p$tc, p$hdl, p$sbp, p$rxbp)
write.csv(data.frame(id = p$id, risk = ifelse(is.na(risk), "", sprintf("%.17g", risk))),
          file.path(fx, "preventr_0.12.2.csv"), row.names = FALSE, quote = FALSE)
cat(nrow(p), "patients,", sum(is.na(risk)), "missing\n")
