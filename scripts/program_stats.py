"""Which perturbations / groups drive which programs (program usage per group vs a reference).

For each group (e.g. perturbation target or guide) and program: mean usage, log2 fold change vs reference,
Mann-Whitney U p-value, BH FDR. Reference: control cells for baseline programs; for case_* programs (never fit
on control cells) the other non-control cells. Also lists the groups of each program's top-usage cells.

Usage:
  python scripts/program_stats.py --results out/results --h5ad data.h5ad --groupby target --control control --out out/stats \
      [--split-multi] [--min-cells 10] [--top-cells 50]
--split-multi: groupby holds comma lists (e.g. called_guides); a cell counts for every label it carries.
Writes usage_stats.csv (long), usage_log2fc.csv (groups x programs), top_groups_per_program.csv, top_cells_groups.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

from results_io import load_H, load_obs


def stats(H, labels, control, min_cells):
    ctrl = labels == control
    rows = []
    for g in labels[~ctrl].unique():
        m = (labels == g).values
        if m.sum() < min_cells:
            continue
        for p in H.columns:
            ref = ~ctrl.values if p.startswith("case_") else ctrl.values
            ref = ref & ~m
            x, y = H.loc[m, p].values, H.loc[ref, p].values
            if len(y) == 0:
                continue
            rows.append({"group": g, "program": p, "n_cells": int(m.sum()), "mean_usage": x.mean(), "ref_mean": y.mean(),
                         "log2fc": np.log2((x.mean() + 1e-6) / (y.mean() + 1e-6)),
                         "pvalue": mannwhitneyu(x, y).pvalue if x.std() + y.std() > 0 else 1.0})
    df = pd.DataFrame(rows)
    df["fdr"] = false_discovery_control(df["pvalue"].values)
    return df.sort_values("pvalue")


_H = pd.DataFrame({"baseline_0": [1, 1, 1, 5, 5, 5.0], "case_0": [0, 0, 0, 2, 2, 2.0]})
_s = stats(_H, pd.Series(["c", "c", "c", "A", "A", "A"]), "c", 2)
assert _s.loc[_s.program == "baseline_0", "log2fc"].iloc[0] > 2 and len(_s[_s.program == "case_0"]) == 0  # no non-control ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--h5ad", required=True)
    p.add_argument("--groupby", required=True)
    p.add_argument("--control", required=True, help="control label in --groupby")
    p.add_argument("--split-multi", action="store_true")
    p.add_argument("--min-cells", type=int, default=10)
    p.add_argument("--top-cells", type=int, default=50)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    H = load_H(a.results)
    obs = load_obs(a.h5ad, H)
    H = H.loc[obs.index]
    lab = obs[a.groupby].astype(str)
    if a.split_multi:
        lab = lab.str.split(",").explode().str.strip()
        H = H.loc[lab.index]
        H.index = lab.index = range(len(lab))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = stats(H, lab, a.control, a.min_cells)
    df.to_csv(out / "usage_stats.csv", index=False)
    df.pivot(index="group", columns="program", values="log2fc").to_csv(out / "usage_log2fc.csv")
    sig = df[(df.fdr <= 0.05) & (df.log2fc > 0)]
    sig.sort_values("log2fc", ascending=False).groupby("program").head(3).sort_values("program").to_csv(
        out / "top_groups_per_program.csv", index=False)
    top = {pr: lab.loc[H[pr].nlargest(a.top_cells).index].value_counts().head(5).to_dict() for pr in H.columns}
    pd.Series(top).to_csv(out / "top_cells_groups.csv", header=["groups_in_top_cells"])
    print(f"{len(sig)} (group, program) pairs up-used at FDR<=0.05; top:\n{sig.head(15).to_string(index=False)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
