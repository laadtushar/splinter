# The registered mixed-effects logistic model, estimation only (preregistration §5); it decides no hypothesis.
#
#   Rscript mixed_model.R <model.csv from `python -m splinter.eval.mixed_model export`> <report.json, new, outside the public repo>
#
# Needs R with lme4 (GPL >= 2) and jsonlite (MIT). Fitted by maximum likelihood with glmer's Laplace approximation (nAGQ = 1; lme4 offers
# adaptive Gauss-Hermite quadrature only for a single scalar random effect, so it cannot fit the larger steps below).
#
# The registered simplification order (drop correlations, then slopes; never intercepts). A step is left when the fit errors, warns, reports a
# convergence message or is singular (that rule is not registered); the last step is kept whatever it reports:
#   maximal       (1 + arm + position | rater)
#   uncorrelated  (1 + arm + position || rater)
#   intercepts    (1 | rater)
# The `rater:item` intercept of `(1 | rater/item)` is added when some rater rated an item twice. Otherwise every rater:item holds one binary trial and
# its variance cannot be estimated (https://ms.mcmaster.ca/~bolker/R/misc/foxchapter/14-Fox-Chap13.pdf), so it is left out and the report says so.
suppressPackageStartupMessages(library(lme4))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript mixed_model.R <model.csv> <report.json>")
if (file.exists(args[2])) stop("the report exists; outputs are never overwritten")
d <- read.csv(args[1], colClasses = c("integer", rep("character", 4)))
if (!identical(names(d), c("correct", "arm", "position", "rater", "item"))) stop("not the exported columns")
if (!"A3" %in% d$arm || length(unique(d$arm)) < 2 || length(unique(d$rater)) < 2) stop("need arm A3, another arm and at least 2 raters")

# numeric 0/1 columns (A3 and left are the reference): lme4's `||` does not drop the correlations of a factor's levels
others <- sort(setdiff(unique(d$arm), "A3"))
terms <- paste0("arm", others)
for (a in others) d[[paste0("arm", a)]] <- as.numeric(d$arm == a)
d$real_right <- as.numeric(d$position == "right")
terms <- c(terms, "real_right")
repeated <- anyDuplicated(d[, c("rater", "item")]) > 0
fixed <- paste(terms, collapse = " + ")
item <- if (repeated) " + (1 | rater:item)" else ""
steps <- list(
  maximal = paste0("(1 + ", fixed, " | rater)"),
  uncorrelated = paste0("(1 + ", fixed, " || rater)"),
  intercepts = "(1 | rater)")

tried <- list()
for (name in names(steps)) {
  formula <- paste0("correct ~ ", fixed, " + ", steps[[name]], item)
  notes <- character()
  fit <- withCallingHandlers(
    tryCatch(glmer(as.formula(formula), data = d, family = binomial, nAGQ = 1,
                   control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))),
             error = function(e) { notes <<- c(notes, conditionMessage(e)); NULL }),
    warning = function(w) { notes <<- c(notes, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) invokeRestart("muffleMessage"))
  if (!is.null(fit)) {
    notes <- unique(c(notes, unlist(fit@optinfo$conv$lme4$messages)))
    if (isSingular(fit)) notes <- unique(c(notes, "singular fit"))
  }
  tried[[length(tried) + 1]] <- list(step = name, formula = formula, problems = as.list(notes))
  if (!is.null(fit) && length(notes) == 0) break
}
if (is.null(fit)) stop("no step could be fitted: ", paste(notes, collapse = "; "))

co <- coef(summary(fit))
coefficients <- lapply(setNames(rownames(co), rownames(co)), function(n) {
  b <- co[n, "Estimate"]
  se <- co[n, "Std. Error"]
  list(estimate = b, se = se, z = co[n, "z value"], p_two_sided = co[n, "Pr(>|z|)"], ci95 = c(b - qnorm(0.975) * se, b + qnorm(0.975) * se))
})
report <- list(
  note = "estimation only: the rater-level t tests of rating_score decide; a disagreement is reported beside them",
  method = paste0("lme4 ", packageVersion("lme4"), " glmer, binomial logit, Laplace approximation (nAGQ = 1), Wald z; ", R.version.string),
  reference = "arm A3, real reply on the left; estimates are log-odds of choosing the real reply",
  trials = nrow(d), raters = length(unique(d$rater)), step = name, tried = tried,
  item_intercept = if (repeated) "fitted" else "not identified (one trial per rater and item), left out",
  random_sd = lapply(VarCorr(fit), function(v) as.list(attr(v, "stddev"))),
  coefficients = coefficients)
# the model's side of the two registered contrasts it shares with a t test: H1 one-sided (A0 above A3), H7 two-sided
if ("armA0" %in% rownames(co)) {
  p <- pnorm(co["armA0", "z value"], lower.tail = FALSE)
  report$H1_wald <- list(p_one_sided = p, rejects_at_0.05 = p < 0.05)
}
if ("armA3o" %in% rownames(co)) {
  p <- co["armA3o", "Pr(>|z|)"]
  report$H7_wald <- list(p_two_sided = p, rejects_at_0.05 = p < 0.05)
}
Sys.umask("077")
jsonlite::write_json(report, args[2], auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("step:", name, " trials:", nrow(d), " raters:", report$raters, "\n")
