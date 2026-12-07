"""Which perturbations / groups drive which programs (program usage per group vs a reference).

For each group (e.g. perturbation target or guide) and program: mean usage, log2 fold change and difference vs
reference, p-value, BH FDR (global and within each group). Reference: control cells for baseline programs (or the
other non-control cells with --reference others); for case_* programs (never fit on control cells) always the other
non-control cells. Also lists the groups of each program's top-usage cells.

Usage:
  python scripts/program_stats.py --results out/results --h5ad data.h5ad --groupby target --control control --out out/stats \
      [--method mwu|limma] [--reference control|others] [--split-multi] [--min-cells 10] [--top-cells 50]
--method mwu: Mann-Whitney U per program (default). limma: limma lmFit + eBayes moderated t on the mean difference,
  variances shrunk across programs (the CAD regulator analysis: --method limma --reference others --min-cells 20).
--split-multi: groupby holds comma lists (e.g. called_guides); a cell counts for every label it carries.
Writes usage_stats.csv (long), usage_log2fc.csv (groups x programs), top_groups_per_program.csv, top_cells_groups.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma
from scipy.stats import false_discovery_control, mannwhitneyu, t as tdist

from results_io import load_H, load_obs


def _trigamma_inverse(x):
    """limma::trigammaInverse, Newton's method."""
    if x > 1e7:
        return 1 / np.sqrt(x)
    if x < 1e-6:
        return 1 / x
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1 - tri / x) / polygamma(2, y)
        y += dif
        if -dif / y < 1e-8:
            break
    return y


def _fit_f_dist(s2, d):
    """limma::fitFDist (equal df): prior df d0 and prior variance s20 of the residual variances."""
    if len(s2) < 2:
        return 0.0, 0.0
    x = np.maximum(s2, 0)
    med = np.median(x)
    x = np.maximum(x, 1e-5 * (med if med > 0 else 1))
    e = np.log(x) - digamma(d / 2) + np.log(d / 2)
    evar = e.var(ddof=1) - polygamma(1, d / 2)
    if evar <= 0:
        return np.inf, np.exp(e.mean())
    d0 = 2 * _trigamma_inverse(evar)
    return d0, np.exp(e.mean() + digamma(d0 / 2) - np.log(d0 / 2))


def limma_t(x, y):
    """limma lmFit(~0+group) + contrasts.fit(target-other) + eBayes for every column (program) at once.
    x: group cells x programs, y: reference cells x programs. Returns mean difference, moderated t, p."""
    n1, n0 = len(x), len(y)
    d = n1 + n0 - 2
    diff = x.mean(0) - y.mean(0)
    s2 = (((x - x.mean(0)) ** 2).sum(0) + ((y - y.mean(0)) ** 2).sum(0)) / d
    d0, s20 = _fit_f_dist(s2, d)
    s2post = np.full_like(s2, s20) if np.isinf(d0) else (d0 * s20 + d * s2) / (d0 + d)
    t = diff / np.sqrt(s2post * (1 / n1 + 1 / n0))
    return diff, t, 2 * tdist.sf(np.abs(t), min(d + d0, d * len(s2)))


def stats(H, labels, control, min_cells, method="mwu", reference="control"):
    ctrl = (labels == control).values
    case = [p for p in H.columns if p.startswith("case_")]
    base = [p for p in H.columns if not p.startswith("case_")]
    rows = []
    for g in labels[~ctrl].unique():
        m = (labels == g).values
        if m.sum() < min_cells:
            continue
        # case_* programs were never fit on control cells, so they are always compared with the other non-control cells
        for progs, ref in ((base, ~ctrl if reference == "others" else ctrl), (case, ~ctrl)):
            ref = ref & ~m
            if not progs or not ref.any():
                continue
            x, y = H.loc[m, progs].values, H.loc[ref, progs].values
            if method == "limma":
                diff, t, p = limma_t(x, y)
            else:
                diff, t = x.mean(0) - y.mean(0), np.full(len(progs), np.nan)
                p = [mannwhitneyu(x[:, j], y[:, j]).pvalue if x[:, j].std() + y[:, j].std() > 0 else 1.0
                     for j in range(len(progs))]
            rows += [{"group": g, "program": pr, "n_cells": int(m.sum()), "n_ref": int(ref.sum()),
                      "mean_usage": x[:, j].mean(), "ref_mean": y[:, j].mean(), "diff": diff[j],
                      "log2fc": np.log2((x[:, j].mean() + 1e-6) / (y[:, j].mean() + 1e-6)), "t": t[j], "pvalue": p[j]}
                     for j, pr in enumerate(progs)]
    df = pd.DataFrame(rows)
    df["fdr"] = false_discovery_control(df["pvalue"].values)
    df["fdr_within_group"] = df.groupby("group")["pvalue"].transform(lambda v: false_discovery_control(v.values))
    return df.sort_values("pvalue")


_H = pd.DataFrame({"baseline_0": [1, 1, 1, 5, 5, 5.0], "case_0": [0, 0, 0, 2, 2, 2.0]})
_s = stats(_H, pd.Series(["c", "c", "c", "A", "A", "A"]), "c", 2)
assert _s.loc[_s.program == "baseline_0", "log2fc"].iloc[0] > 2 and len(_s[_s.program == "case_0"]) == 0  # no non-control ref
assert abs(polygamma(1, _trigamma_inverse(0.3)) - 0.3) < 1e-8


def _selftest_limma():
    from scipy.stats import ttest_ind
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(4000, 30)), rng.normal(size=(6000, 30))
    x[:, 0] += 0.2
    diff, t, p = limma_t(x, y)
    # with thousands of cells the moderation is negligible, so it must match the pooled two-sample t-test
    assert np.allclose(t, ttest_ind(x, y).statistic, atol=0.1) and p[0] < 1e-10 and np.allclose(diff, x.mean(0) - y.mean(0))
    # with few cells and equal true variances, eBayes pulls every program's variance toward a common prior
    xs, ys = rng.normal(size=(4, 200)), rng.normal(size=(4, 200))
    d0, _ = _fit_f_dist(((xs - xs.mean(0)) ** 2 + (ys - ys.mean(0)) ** 2).sum(0) / 6, 6)
    assert d0 > 20, d0
    lab = pd.Series(["c"] * 6 + ["A"] * 3 + ["B"] * 3)
    H = pd.DataFrame({"baseline_0": [1.0] * 6 + [5, 5.1, 4.9, 1, 1.1, 0.9], "case_0": [0.0] * 6 + [2, 2.1, 1.9, 0, 0.1, 0.2]})
    s = stats(H, lab, "c", 2, "limma", "others")
    assert (s.n_ref == 3).all() and s.query("group == 'A'")["diff"].gt(0).all()  # reference = other targets only


_selftest_limma()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--h5ad", required=True)
    p.add_argument("--groupby", required=True)
    p.add_argument("--control", required=True, help="control label in --groupby")
    p.add_argument("--method", choices=["mwu", "limma"], default="mwu")
    p.add_argument("--reference", choices=["control", "others"], default="control",
                   help="baseline_* programs vs control cells, or vs the other non-control groups (case_* always vs others)")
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
    df = stats(H, lab, a.control, a.min_cells, a.method, a.reference)
    (out / "params.json").write_text(json.dumps(vars(a), indent=1))  # read by report.py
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
