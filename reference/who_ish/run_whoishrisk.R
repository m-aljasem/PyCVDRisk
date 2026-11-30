# Run whoishRisk 1.0 unmodified on the report's 20,000 patients. Run from repo root, after report.py has
# written fixtures/whoishrisk_patients.csv: Rscript reference/who_ish/run_whoishrisk.R
# The vendored copy (source/whoishRisk) has no package skeleton, so it is installed into a temporary
# library from a minimal one: R/WHOISHRisk.R and inst/extdata/WHO_ISH_Scores.csv, both copied unchanged.
src <- "reference/who_ish/source/whoishRisk"
pkg <- file.path(tempdir(), "whoishRisk"); lib <- file.path(tempdir(), "lib")
dir.create(file.path(pkg, "R"), recursive = TRUE); dir.create(file.path(pkg, "inst", "extdata"), recursive = TRUE)
dir.create(lib)
invisible(file.copy(file.path(src, "DESCRIPTION"), pkg))
invisible(file.copy(file.path(src, "WHOISHRisk.R"), file.path(pkg, "R")))
invisible(file.copy(file.path(src, "WHO_ISH_Scores.csv"), file.path(pkg, "inst", "extdata")))
writeLines("export(WHO_ISH_Risk)", file.path(pkg, "NAMESPACE"))
install.packages(pkg, repos = NULL, type = "source", lib = lib, quiet = TRUE)
library(whoishRisk, lib.loc = lib)
fx <- "reference/who_ish/fixtures"
p <- read.csv(file.path(fx, "whoishrisk_patients.csv"))
band <- character(nrow(p))
for (r in unique(p$region)) {
  i <- p$region == r
  band[i] <- suppressWarnings(WHO_ISH_Risk(p$age[i], p$male[i], p$smoker[i], p$sbp[i], p$diabetes[i], p$chol[i],
                                           toupper(r)))
}
write.csv(data.frame(id = p$id, band = band), file.path(fx, "whoishrisk_reference.csv"), row.names = FALSE)
writeLines(c(paste("reference: whoishRisk", packageVersion("whoishRisk", lib.loc = lib), "(run unmodified)"),
             paste("R:", R.version.string)),
           file.path(fx, "VERSION"))
