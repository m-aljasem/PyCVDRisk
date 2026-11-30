# Run the developers' revised PCE calculator formula (app.R of github.com/syadlowsky/revised-pooled-ascvd,
# commit b9520df) on the comparison population, unmodified: app.R is parsed, and its two assignments
# female.risk <- ... and male.risk <- ... are evaluated with `input` set to the patients (the app's own
# arithmetic is vectorised). Shiny is not loaded and nothing else in app.R is run.
#   Rscript reference/pce_revised/run_developer_app.R /path/to/app.R reference/pce_revised/fixtures/patients.csv out.csv
args <- commandArgs(trailingOnly = TRUE)
exprs <- parse(args[1])
found <- list()
walk <- function(e) {
  if (is.call(e)) {
    if (identical(e[[1]], as.name("<-")) && is.name(e[[2]]) && as.character(e[[2]]) %in% c("female.risk", "male.risk"))
      found[[as.character(e[[2]])]] <<- e
    for (a in as.list(e)[-1]) if (!missing(a)) walk(a)
  }
}
for (e in exprs) walk(e)
stopifnot(length(found) == 2)
p <- read.csv(args[2])
input <- list(age = p$age, sex = p$female, black = p$black, dm = p$dm, cursmoke = p$cursmoke,
              totchol = p$tc, hdlc = p$hdl, sysbp = p$sbp, rxbp = p$rxbp)  # app: sex Male=0, Female=1
env <- new.env()
assign("input", input, envir = env)
for (n in names(found)) eval(found[[n]], env)
risk <- ifelse(input$sex == 1, env$female.risk, env$male.risk)  # as the app's ascvd_estimator does
write.csv(data.frame(id = p$id, risk = sprintf("%.17g", risk)), args[3], row.names = FALSE, quote = FALSE)
cat(nrow(p), "patients\n")
