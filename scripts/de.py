"""Differential testing, each group vs a reference, on genes (default) or on program usage (--results).

Methods:
  wilcoxon | t-test | t-test_overestim_var   scanpy rank_genes_groups (fast, no covariates)
  logreg                                     scanpy multivariable logistic classifier (ranking scores, no p-values)
  ols    per-feature multivariable linear regression  feature ~ group + covariates  (t-test on the group coefficient)
  lr     per-feature logistic regression, likelihood-ratio test  group ~ feature + covariates  vs  group ~ covariates
  perm   permutation Welch t-test (label shuffles; p floor = 1/(n_perm+1))
--covariates (ols, lr) adjusts for e.g. depth or batch: numeric columns are z-scored, categorical ones one-hot.

Every CSV has feature index + log2FoldChange + pvalue + padj, so it plugs into enrich.py --de-csv and plots.py --de-csv.

Usage:
  python scripts/de.py --h5ad D --groupby target --reference control --out DE [--layer counts] [--groups TTN,FLNC] \
      [--method wilcoxon|t-test|logreg|ols|lr|perm] [--covariates total_counts,pct_counts_mt] [--n-perm 2000]
  python scripts/de.py --results R --h5ad D --groupby target --reference control --method ols --out DE_usage
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats

from results_io import load_H, load_obs

SCANPY = ("wilcoxon", "t-test", "t-test_overestim_var", "logreg")


def covariate_matrix(obs, cols):
    if not cols:
        return np.zeros((len(obs), 0))
    parts = []
    for c in cols:
        v = obs[c]
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            x = v.astype(float).values
            parts.append(((x - x.mean()) / (x.std() + 1e-12))[:, None])
        else:
            parts.append(pd.get_dummies(v.astype(str), drop_first=True).values.astype(float))
    return np.hstack(parts)


def ols(Y, g, C):
    X = np.column_stack([np.ones(len(g)), g, C])
    XtXi = np.linalg.pinv(X.T @ X)
    B = XtXi @ (X.T @ Y)
    dof = len(g) - X.shape[1]
    se = np.sqrt(((Y - X @ B) ** 2).sum(0) / dof * XtXi[1, 1])
    t = np.divide(B[1], se, out=np.zeros_like(se), where=se > 0)
    return B[1], 2 * stats.t.sf(np.abs(t), dof)


def lr_test(Y, g, C):
    from sklearn.linear_model import LogisticRegression

    def loglik(X):
        if X.shape[1] == 0:
            pr = np.full(len(g), g.mean())
            coef = 0.0
        else:
            m = LogisticRegression(penalty=None, max_iter=500).fit(X, g)
            pr, coef = m.predict_proba(X)[:, 1], m.coef_[0, 0]
        pr = pr.clip(1e-12, 1 - 1e-12)
        return (g * np.log(pr) + (1 - g) * np.log(1 - pr)).sum(), coef

    ll0, _ = loglik(C)
    coef, p = np.zeros(Y.shape[1]), np.ones(Y.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # separation / convergence warnings on near-perfect markers
        for j in range(Y.shape[1]):
            if Y[:, j].std() == 0:
                continue
            ll1, coef[j] = loglik(np.column_stack([Y[:, j], C]))
            p[j] = stats.chi2.sf(max(0.0, 2 * (ll1 - ll0)), 1)
    return coef, p


def _welch(Y, G):
    """Welch t for every column of Y and every 0/1 label column of G at once (two matmuls)."""
    n1 = G.sum(0)
    n0 = len(G) - n1
    s1, q1 = Y.T @ G, (Y ** 2).T @ G
    tot, totq = Y.sum(0)[:, None], (Y ** 2).sum(0)[:, None]
    m1, m0 = s1 / n1, (tot - s1) / n0
    v1 = (q1 - n1 * m1 ** 2) / (n1 - 1)
    v0 = (totq - q1 - n0 * m0 ** 2) / (n0 - 1)
    return (m1 - m0) / np.sqrt(np.maximum(v1 / n1 + v0 / n0, 1e-12))


def perm_test(Y, g, n_perm, rng):
    t_obs = _welch(Y, g[:, None])[:, 0]
    exceed = np.zeros(len(t_obs))
    for b in range(0, n_perm, 200):
        P = np.stack([rng.permutation(g) for _ in range(min(200, n_perm - b))], 1)
        exceed += (np.abs(_welch(Y, P)) >= np.abs(t_obs)[:, None]).sum(1)
    return t_obs, (exceed + 1) / (n_perm + 1)


def test_group(X, g, C, method, n_perm, rng, logged):
    """X cells x features (dense or sparse), g 0/1 array. Gene chunks keep memory near 200 MB."""
    chunk = max(100, int(2.5e7 / len(g)))
    eff, p, m1, m0, pct1, pct0 = [], [], [], [], [], []
    for s in range(0, X.shape[1], chunk):
        Y = X[:, s:s + chunk]
        Y = np.asarray(Y.toarray() if sp.issparse(Y) else Y, dtype=np.float64)
        e, pv = {"ols": lambda: ols(Y, g, C), "lr": lambda: lr_test(Y, g, C),
                 "perm": lambda: perm_test(Y, g, n_perm, rng)}[method]()
        eff.append(e), p.append(pv)
        m1.append(Y[g == 1].mean(0)), m0.append(Y[g == 0].mean(0))
        pct1.append((Y[g == 1] > 0).mean(0)), pct0.append((Y[g == 0] > 0).mean(0))
    m1, m0 = np.concatenate(m1), np.concatenate(m0)
    if logged:
        m1, m0 = np.expm1(m1), np.expm1(m0)
    p = np.concatenate(p)
    return pd.DataFrame({"log2FoldChange": np.log2((m1 + 1e-9) / (m0 + 1e-9)), "effect": np.concatenate(eff),
                         "pvalue": p, "padj": stats.false_discovery_control(p),
                         "pct_group": np.concatenate(pct1), "pct_ref": np.concatenate(pct0)})


def _selftest():
    rng = np.random.default_rng(0)
    g = np.repeat([0.0, 1.0], 40)
    Y = rng.normal(size=(80, 3))
    Y[:, 0] += 2 * g
    C = rng.normal(size=(80, 1))
    for m in ("ols", "lr", "perm"):
        r = test_group(Y, g, C, m, 300, rng, logged=False)
        assert r.pvalue[0] < 0.01 and r.pvalue[1] > 0.01, (m, r.pvalue.tolist())


_selftest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5ad", required=True)
    p.add_argument("--results", help="test program usage (H) instead of genes")
    p.add_argument("--groupby", required=True)
    p.add_argument("--reference", default="rest", help="control label, or 'rest'")
    p.add_argument("--groups", help="comma list; default every group with enough cells")
    p.add_argument("--layer", help="raw-count layer (default .X)")
    p.add_argument("--log-normalized", action="store_true", help="matrix is already normalized + log1p")
    p.add_argument("--method", default="wilcoxon", choices=SCANPY + ("ols", "lr", "perm"))
    p.add_argument("--covariates", help="obs columns to adjust for (ols, lr)")
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--min-pct", type=float, default=0.01, help="genes: drop those detected in fewer cells (ols, lr, perm)")
    p.add_argument("--min-cells", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    if a.results:
        H = load_H(a.results)
        obs = load_obs(a.h5ad, H)
        if a.reference != "rest" and any(c.startswith("case_") for c in H.columns):
            # control cells have case_* usage 0 by construction; compare those programs among case cells (program_stats.py)
            print("dropping case_* programs: not fit on control cells (use --reference rest or program_stats.py)")
            H = H[[c for c in H.columns if not c.startswith("case_")]]
        adata = sc.AnnData(H.loc[obs.index].values.astype(np.float32), obs=obs)
        adata.var_names = H.columns
        logged = False
    else:
        adata = sc.read_h5ad(a.h5ad)
        if a.layer:
            adata.X = adata.layers[a.layer]
        if not a.log_normalized:
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
        logged = True
    adata.obs[a.groupby] = adata.obs[a.groupby].astype(str).astype("category")
    vc = adata.obs[a.groupby].value_counts()
    if a.reference != "rest" and a.reference not in vc:
        raise SystemExit(f"reference {a.reference!r} not in obs[{a.groupby}]: {vc.index[:20].tolist()}")
    groups = a.groups.split(",") if a.groups else [g for g, n in vc.items() if n >= a.min_cells and g != a.reference]
    print(f"{len(groups)} groups vs {a.reference} ({a.method}); skipped (< {a.min_cells} cells): "
          f"{[g for g, n in vc.items() if n < a.min_cells][:20]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    (out / "params.json").write_text(json.dumps(vars(a), indent=1))  # read by report.py
    results = {}
    if a.method in SCANPY:
        sc.tl.rank_genes_groups(adata, a.groupby, groups=groups, reference=a.reference, method=a.method, pts=True)
        for g in groups:
            results[g] = sc.get.rank_genes_groups_df(adata, group=g).rename(columns={
                "names": "feature", "logfoldchanges": "log2FoldChange", "pvals_adj": "padj", "pvals": "pvalue",
                "pct_nz_group": "pct_group", "pct_nz_reference": "pct_ref"}).set_index("feature")
    else:
        lab = adata.obs[a.groupby].astype(str).values
        rng = np.random.default_rng(a.seed)
        covs = a.covariates.split(",") if a.covariates else []
        for g in groups:
            m = (lab == g) | ((lab != g) if a.reference == "rest" else (lab == a.reference))
            sub = adata[m]
            X = sub.X
            keep = np.ones(sub.n_vars, bool)
            if not a.results:
                keep = np.asarray((X > 0).mean(0)).ravel() >= a.min_pct
                X = X[:, keep]
            df = test_group(X, (lab[m] == g).astype(float), covariate_matrix(sub.obs, covs), a.method, a.n_perm, rng, logged)
            results[g] = df.set_index(sub.var_names[keep]).sort_values("pvalue")
    for g, df in results.items():
        df.index.name = "feature"
        df.to_csv(out / f"de_{g.replace('/', '_')}.csv")
        if "padj" in df and df["padj"].notna().any():
            sig = df["padj"] <= 0.05
            print(f"{g}: {sig.sum()} padj<=0.05 (up {(sig & (df.log2FoldChange > 0)).sum()})")
    pd.concat({g: df for g, df in results.items()}, names=["group"]).to_csv(out / "de_all.csv")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
