"""Figures for DeltaNMF results. Each sub-command writes PNGs to --out.

  embed    UMAP / t-SNE / PCA of cells, on program usage (default) or on expression (--on expr),
           colored by obs columns and the most variable programs
  heatmap  mean usage per group x program (z-scored per program)
  overlap  Jaccard overlap of the top-N genes between programs (redundancy check)
  volcano  DE table with one program's top genes highlighted

Usage:
  python scripts/plots.py embed   --results R --h5ad D --color condition,target [--method umap,tsne,pca] [--on usage|expr] --out F
  python scripts/plots.py heatmap --results R --h5ad D --groupby target [--min-cells 10] --out F
  python scripts/plots.py overlap --results R [--top-n 50] --out F
  python scripts/plots.py volcano --results R --de-csv de.csv --program case_0 [--h5ad D] [--top-n 50] --out F
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import seaborn as sns  # noqa: E402

from results_io import load_H, load_W, load_obs  # noqa: E402


def embed(a, out):
    H = load_H(a.results)
    obs = load_obs(a.h5ad, H)
    H = H.loc[obs.index]
    if a.on == "usage":
        ad = sc.AnnData(np.log1p(H.values.astype(np.float32)), obs=obs)
        ad.var_names = [f"_{c}" for c in H.columns]  # raw usage goes in obs under the plain name
        sc.pp.scale(ad)
        sc.pp.pca(ad, n_comps=min(30, H.shape[1] - 1))
    else:
        ad = sc.read_h5ad(a.h5ad)[obs.index].copy()
        if a.layer:
            ad.X = ad.layers[a.layer]
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
        sc.pp.highly_variable_genes(ad, n_top_genes=2000, subset=True)
        sc.pp.scale(ad, max_value=10)
        sc.pp.pca(ad, n_comps=30)
    top_prog = H.var().sort_values(ascending=False).index[: a.n_programs].tolist()
    for c in top_prog:
        ad.obs[c] = H[c].values
    colors = [c for c in (a.color.split(",") if a.color else []) if c in ad.obs] + top_prog
    for m in a.method.split(","):
        if m == "umap":
            sc.pp.neighbors(ad)
            sc.tl.umap(ad)
        elif m == "tsne":
            sc.tl.tsne(ad)
        fig = getattr(sc.pl, m)(ad, color=colors, ncols=4, show=False, return_fig=True, frameon=False)
        fig.savefig(out / f"{m}_{a.on}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def heatmap(a, out):
    H = load_H(a.results)
    obs = load_obs(a.h5ad, H)
    H = H.loc[obs.index]
    g = obs[a.groupby].astype(str)
    keep = g.map(g.value_counts()) >= a.min_cells
    M = H[keep.values].groupby(g[keep].values).mean()
    M = (M - M.mean()) / (M.std() + 1e-12)
    cg = sns.clustermap(M, cmap="RdBu_r", center=0, figsize=(max(6, 0.35 * M.shape[1]), max(6, 0.25 * M.shape[0])))
    cg.savefig(out / f"usage_heatmap_{a.groupby}.png", dpi=150)


def overlap(a, out):
    W = load_W(a.results)
    tops = {p: set(W[p].nlargest(a.top_n).index) for p in W.columns}
    J = pd.DataFrame([[len(tops[x] & tops[y]) / len(tops[x] | tops[y]) for y in W.columns] for x in W.columns],
                     index=W.columns, columns=W.columns)
    J.to_csv(out / f"top{a.top_n}_jaccard.csv")
    cg = sns.clustermap(J, cmap="viridis", vmin=0, vmax=1, figsize=(max(6, 0.3 * len(J)),) * 2)
    cg.savefig(out / f"top{a.top_n}_jaccard.png", dpi=150)


def volcano(a, out):
    W = load_W(a.results, a.h5ad)
    genes = set(W[a.program].nlargest(a.top_n).index.astype(str).str.upper())
    de = pd.read_csv(a.de_csv, index_col=0)
    x, y = de[a.lfc_col], -np.log10(de[a.padj_col].clip(lower=1e-300))
    hit = de.index.astype(str).str.upper().isin(genes)
    plt.figure(figsize=(7, 6))
    plt.scatter(x[~hit], y[~hit], s=4, c="lightgrey", label="all genes")
    plt.scatter(x[hit], y[hit], s=25, c="crimson", edgecolor="k", label=f"{a.program} top {a.top_n} ({hit.sum()} in DE)")
    plt.axvline(0, ls="--", c="k", lw=0.8)
    plt.axhline(-np.log10(0.05), ls=":", c="k", lw=0.8)
    plt.xlabel("log2 fold change")
    plt.ylabel("-log10 adjusted p")
    plt.legend()
    plt.savefig(out / f"volcano_{a.program}.png", dpi=150, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["embed", "heatmap", "overlap", "volcano"])
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--h5ad")
    p.add_argument("--layer")
    p.add_argument("--color")
    p.add_argument("--method", default="umap")
    p.add_argument("--on", choices=["usage", "expr"], default="usage")
    p.add_argument("--n-programs", type=int, default=8, help="most variable programs to color by")
    p.add_argument("--groupby")
    p.add_argument("--min-cells", type=int, default=10)
    p.add_argument("--top-n", type=int, default=50)
    p.add_argument("--de-csv")
    p.add_argument("--program")
    p.add_argument("--lfc-col", default="log2FoldChange")
    p.add_argument("--padj-col", default="padj")
    a = p.parse_args()
    need = {"embed": ["h5ad"], "heatmap": ["h5ad", "groupby"], "volcano": ["de_csv", "program"]}.get(a.kind, [])
    if missing := [f"--{n.replace('_', '-')}" for n in need if not getattr(a, n)]:
        p.error(f"{a.kind} needs {' '.join(missing)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    globals()[a.kind](a, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
