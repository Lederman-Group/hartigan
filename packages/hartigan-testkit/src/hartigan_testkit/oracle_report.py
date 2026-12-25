# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""R-fixture agreement table.

    python -m hartigan_testkit.oracle_report --hk-impl 'hartigan.hartigan_wong*' [-o table.md]

For every Hartigan-Wong run of the R oracle fixtures and every selected
adapter: are labels identical (label j = cluster of initial centre j), is the
iteration count equal (``min(R iter, iter.max)``), and is the convergence flag
equal (``ifault == 0``)?  R error runs only report whether the adapter raised
``ValueError`` (a declared policy, not counted).  Prints a Markdown table plus
per-adapter totals over the runs R completed.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from typing import Any

import numpy as np

from .adapter import Unsupported
from .fixtures import load_case, load_manifest, oracle_cases
from .registry import select_adapters


def _cell(adapter: Any, c: Any, r: Any) -> tuple[str, bool | None]:
    kw = dict(init_centers=c.init_centers, max_iter=r.iter_max, order="index")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = adapter.fit(c.X, c.k, **kw)
    except Unsupported as exc:
        return f"n/a ({exc})", None
    except ValueError as exc:
        if r.error is not None:
            return "raises (as R)", None
        return f"ValueError: {exc}"[:60], False
    if r.error is not None:
        return "accepts (R: error)", None
    lab = np.asarray(res["labels"])
    nd = int((lab != r.labels).sum())
    it_ok = c.k == 1 or int(res["n_iter"]) == r.expected_n_iter
    cv_ok = c.k == 1 or bool(res["converged"]) == r.converged
    if nd == 0 and it_ok and cv_ok:
        return "ok", True
    parts = []
    if nd:
        parts.append(f"{nd} labels")
    if not it_ok:
        parts.append(f"iter {res['n_iter']} vs {r.expected_n_iter}")
    if not cv_ok:
        parts.append(f"converged {res['converged']}")
    return "DIFF: " + ", ".join(parts), False


def build_table(spec: str) -> str:
    adapters = select_adapters(spec)
    man = load_manifest()
    rows = []
    totals = {a.id: [0, 0] for a in adapters}
    for name in oracle_cases():
        c = load_case(name)
        for r in c.runs:
            if r.algorithm != "Hartigan-Wong":
                continue
            rdesc = f"error: {r.error[:30]}" if r.error else f"iter {r.iter}, ifault {r.ifault}"
            cells = []
            for a in adapters:
                txt, ok = _cell(a, c, r)
                if ok is not None:
                    totals[a.id][0] += int(ok)
                    totals[a.id][1] += 1
                cells.append(txt)
            rows.append(f"| {name} | {r.iter_max} | {rdesc} | " + " | ".join(cells) + " |")
    head = (
        "| case | iter.max | R | " + " | ".join(a.id for a in adapters) + " |\n"
        "|---|---|---|" + "---|" * len(adapters)
    )
    tot = (
        "| **total agreeing** | | | "
        + " | ".join(f"**{totals[a.id][0]}/{totals[a.id][1]}**" for a in adapters)
        + " |"
    )
    hdr = (
        f"R oracle agreement (R: {man['R']['R_version']}; fixtures generated "
        f"{man['generated']}); 'ok' = identical labels, iteration count and "
        "convergence flag.\n\n"
    )
    return hdr + head + "\n" + "\n".join(rows) + "\n" + tot + "\n"


def build_flavour_matrix(spec: str) -> str:
    """Adapters x Hartigan-Wong switch combinations: runs with identical
    labels, iteration count and convergence / comparable runs (oracle error
    and safety-stop runs excluded)."""
    from .fixtures import hw_flavour_cases, load_hw_case
    from .hw_variants import VARIANTS, variant_key

    adapters = select_adapters(spec)
    keys = [variant_key(v) for v in VARIANTS]
    tot = {(a.id, k): [0, 0] for a in adapters for k in keys}
    for name in hw_flavour_cases():
        c = load_hw_case(name)
        for r in c.runs:
            if r.ifault in (1, 3, 5) or r.labels is None:
                continue
            for a in adapters:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = a.fit(
                            c.X,
                            c.k,
                            init_centers=c.init_centers,
                            max_iter=r.iter_max,
                            order="index",
                        )
                except (Unsupported, ValueError):
                    continue
                ok = (
                    np.array_equal(np.asarray(res["labels"]), r.labels)
                    and int(res["n_iter"]) == r.niter
                    and bool(res["converged"]) == r.converged
                )
                t = tot[(a.id, r.variant)]
                t[0] += int(ok)
                t[1] += 1
    lines = [
        "| adapter | " + " | ".join(f"`{k.replace(',prec=f64', '')}`" for k in keys) + " |",
        "|---|" + "---|" * len(keys),
    ]
    for a in adapters:
        cells = []
        for k in keys:
            ok, n = tot[(a.id, k)]
            cells.append(f"**{ok}/{n}**" if n and ok == n else f"{ok}/{n}")
        lines.append(f"| {a.id} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hk-impl", default="default", help="adapter selection (as for pytest)")
    p.add_argument("-o", "--output", default=None, help="write the Markdown table here")
    p.add_argument(
        "--flavours",
        action="store_true",
        help="adapter x Hartigan-Wong switch matrix on fixtures/hw_flavours",
    )
    args = p.parse_args(argv)
    table = build_flavour_matrix(args.hk_impl) if args.flavours else build_table(args.hk_impl)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(table)
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
