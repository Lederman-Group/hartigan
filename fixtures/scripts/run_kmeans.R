# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Run stats::kmeans on every prepared case (black-box oracle).
# Usage: Rscript run_kmeans.R <workdir>
# Input  per case <work>/cases/<name>/: X.f64, centers.f64 (row-major float64), case.json
# Output per case and run r<j>_: cluster.i32, centers.f64, withinss.f64, size.i32, result.json
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
work <- if (length(args)) args[1] else "work"
rd <- function(path, n, d) matrix(readBin(path, "double", n = n * d, size = 8, endian = "little"),
                                  nrow = n, ncol = d, byrow = TRUE)
wbin <- function(x, path, what) {
  con <- file(path, "wb")
  if (what == "int") writeBin(as.integer(x), con, size = 4, endian = "little")
  else writeBin(as.double(x), con, size = 8, endian = "little")
  close(con)
}
hex <- function(v) if (is.null(v)) NULL else sprintf("%a", v)
for (cdir in sort(list.dirs(file.path(work, "cases"), recursive = FALSE))) {
  meta <- fromJSON(file.path(cdir, "case.json"))
  x <- rd(file.path(cdir, "X.f64"), meta$n, meta$d)
  cen <- rd(file.path(cdir, "centers.f64"), meta$k, meta$d)
  runs <- meta$runs
  for (j in seq_len(nrow(runs))) {
    alg <- runs[j, 1]; itmax <- as.integer(runs[j, 2])
    warns <- character(0); err <- NULL
    t0 <- proc.time()[["elapsed"]]
    res <- withCallingHandlers(
      tryCatch(kmeans(x, centers = cen, iter.max = itmax, algorithm = alg),
               error = function(e) { err <<- conditionMessage(e); NULL }),
      warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
    el <- proc.time()[["elapsed"]] - t0
    pre <- file.path(cdir, sprintf("r%d_", j - 1))
    out <- list(algorithm = alg, iter_max = itmax, error = err, warnings = I(warns),
                elapsed_sec = el)
    if (!is.null(res)) {
      wbin(res$cluster, paste0(pre, "cluster.i32"), "int")
      wbin(t(res$centers), paste0(pre, "centers.f64"), "dbl")
      wbin(res$withinss, paste0(pre, "withinss.f64"), "dbl")
      wbin(res$size, paste0(pre, "size.i32"), "int")
      out$iter <- res$iter; out$ifault <- res$ifault
      out$tot_withinss_hex <- hex(res$tot.withinss); out$totss_hex <- hex(res$totss)
      out$tot_withinss <- res$tot.withinss
    }
    writeLines(toJSON(out, auto_unbox = TRUE, null = "null", digits = NA),
               paste0(pre, "result.json"))
  }
  cat(basename(cdir), "\n")
}
si <- paste(capture.output(sessionInfo()), collapse = "\n")
writeLines(toJSON(list(R_version = R.version.string, platform = R.version$platform,
                       sessionInfo = si, La_library = La_library(),
                       blas = extSoftVersion()[["BLAS"]]),
                  auto_unbox = TRUE), file.path(work, "r_session.json"))
