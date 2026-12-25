#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Regenerate the R oracle fixtures (fixtures/r_kmeans/).
#   RSCRIPT=/path/to/Rscript PYTHON=/path/to/python fixtures/scripts/regenerate.sh
# R is used strictly as a black box: we only run stats::kmeans and record its outputs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RSCRIPT="${RSCRIPT:-Rscript}"
PYTHON="${PYTHON:-python}"
WORK="${WORK:-$(mktemp -d "${TMPDIR:-/tmp}/hk_fixtures.XXXXXX")}"
echo "work dir: $WORK"
"$RSCRIPT" "$HERE/export_r_datasets.R" "$WORK"
"$PYTHON" "$HERE/make_inputs.py" "$WORK"
"$RSCRIPT" "$HERE/run_kmeans.R" "$WORK" > "$WORK/run.log"
"$PYTHON" "$HERE/pack.py" "$WORK" "$HERE/../r_kmeans"
