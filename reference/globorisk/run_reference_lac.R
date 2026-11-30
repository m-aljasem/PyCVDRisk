# Globorisk-LAC reference answers from the authors' R package, updated_lac = TRUE.
# Run from repo root:
#   Rscript reference/globorisk/run_reference_lac.R           # release 1.0.2 (commit af8322e), reference_lac.csv
#   Rscript reference/globorisk/run_reference_lac.R ea83370   # developers' fix, reference_lac_ea83370.csv
arg <- commandArgs(trailingOnly = TRUE)
pkg <- "reference/vendor/globorisk"
code <- if (length(arg)) file.path(paste0(pkg, "_", arg[1]), "R", "globorisk.R") else file.path(pkg, "R", "globorisk.R")
tag <- if (length(arg)) paste0("_", arg[1]) else ""
source(code)
load(file.path(pkg, "R", "sysdata.rda"))  # the same file at both commits
fx <- "reference/globorisk/fixtures"
p <- read.csv(file.path(fx, "patients_lac.csv"), na.strings = "")
p$sex01 <- ifelse(p$sex == "female", 1L, 0L)  # package codes 0 = man, 1 = woman
fmt <- function(x) ifelse(is.na(x), "", sprintf("%.17g", x))
out <- data.frame(id = p$id)
for (v in c("lab", "office")) {
  r <- rep(NA_real_, nrow(p))
  for (h in sort(unique(p$horizon))) {
    i <- which(p$horizon == h)
    r[i] <- suppressWarnings(globorisk(
      sex = p$sex01[i], age = p$age[i], sbp = p$sbp[i], tc = p$total_chol[i],
      dm = p$diabetes[i], smk = p$smoker[i], bmi = p$bmi[i], iso = p$country[i],
      year = p$year[i], time = h, version = v, updated_lac = TRUE))
  }
  out[[v]] <- fmt(r)
  cat(v, "NA:", sum(is.na(r)), "\n")
}
write.csv(out, file.path(fx, paste0("reference_lac", tag, ".csv")), row.names = FALSE, quote = FALSE)
writeLines(c(
  "reference: globorisk (authors' R package), vendored at reference/vendor/globorisk",
  paste("package_version:", read.dcf(file.path(pkg, "DESCRIPTION"))[, "Version"]),
  paste("code:", code),
  paste("R:", R.version.string),
  "options: updated_lac = TRUE"
), file.path(fx, paste0("VERSION_lac", tag)))
