# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Export R's built-in datasets used by the oracle fixtures as raw little-endian
# float64 (row-major) + a JSON header.  Usage: Rscript export_r_datasets.R <workdir>
args <- commandArgs(trailingOnly = TRUE)
work <- if (length(args)) args[1] else "work"
dir.create(file.path(work, "rdata"), recursive = TRUE, showWarnings = FALSE)
export <- function(name, x, how) {
  x <- as.matrix(x); storage.mode(x) <- "double"
  con <- file(file.path(work, "rdata", paste0(name, ".f64")), "wb")
  writeBin(as.vector(t(x)), con, size = 8, endian = "little"); close(con)
  writeLines(jsonlite::toJSON(list(n = nrow(x), d = ncol(x), columns = colnames(x),
                                   how = how), auto_unbox = TRUE),
             file.path(work, "rdata", paste0(name, ".json")))
}
export("iris", iris[, 1:4], "datasets::iris[, 1:4]")
export("faithful", faithful, "datasets::faithful")
export("usarrests_scaled", scale(USArrests), "scale(datasets::USArrests)")
