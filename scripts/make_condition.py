"""Derive DeltaNMF condition columns from a per-cell guide/perturbation column (e.g. 'called_guides').

Adds to obs and writes a new .h5ad:
  condition: 'control' (every guide control-like), 'perturbed' (any other guide), 'unassigned' (empty/NaN)
  target:    perturbed gene for single-target cells (guide suffix like _g1 stripped), 'control', 'multi', 'unassigned'
Then run DeltaNMF with --condition-key condition --ntc-key control --case-key perturbed.

Usage: python scripts/make_condition.py in.h5ad out.h5ad --guide-col called_guides [--control-regex REGEX]
"""
import argparse
import re

import anndata as ad
import pandas as pd

from inspect_data import CONTROL_PAT


def classify(val, ctrl):
    if pd.isna(val) or not str(val).strip() or str(val).lower() == "nan":
        return "unassigned", "unassigned"
    guides = [g.strip() for g in str(val).split(",") if g.strip()]
    hits = [g for g in guides if not ctrl.search(g)]
    if not hits:
        return "control", "control"
    targets = {re.sub(r"[_-](g|sg|guide)?\d+$", "", g, flags=re.I) for g in hits}
    return "perturbed", targets.pop() if len(targets) == 1 else "multi"


assert classify("nt_g3", CONTROL_PAT) == ("control", "control")
assert classify("TTN_g1,TTN_g2", CONTROL_PAT) == ("perturbed", "TTN")
assert classify("TTN_g1,nt_g2", CONTROL_PAT) == ("perturbed", "TTN")
assert classify("TTN_g1,FLNC_g2", CONTROL_PAT) == ("perturbed", "multi")
assert classify(float("nan"), CONTROL_PAT)[0] == "unassigned"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("h5ad")
    p.add_argument("out")
    p.add_argument("--guide-col", required=True)
    p.add_argument("--control-regex", default=None, help="override the built-in control pattern")
    a = p.parse_args()
    ctrl = re.compile(a.control_regex, re.I) if a.control_regex else CONTROL_PAT

    adata = ad.read_h5ad(a.h5ad)
    cls = [classify(v, ctrl) for v in adata.obs[a.guide_col].astype(object)]
    adata.obs["condition"] = [c for c, _ in cls]
    adata.obs["target"] = [t for _, t in cls]
    print(adata.obs["condition"].value_counts().to_string())
    print("top targets:\n" + adata.obs["target"].value_counts().head(15).to_string())
    adata.write_h5ad(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
