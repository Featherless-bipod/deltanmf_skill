"""Pathway enrichment of DeltaNMF programs (gseapy): GSEA prerank on each W column and ORA on its top genes.

Reference sets: Enrichr library names (GO_Biological_Process_2023 by default; KEGG_2021_Human is a smaller
set; MSigDB_Hallmark_2020 is smaller still), a local .gmt file (offline), or a DE table (--de-csv) turned
into up / down / significant gene sets, to ask whether a program matches a known disease signature.

Usage:
  python scripts/enrich.py --results out/results --out out/enrich [--h5ad data.h5ad] \
      [--library GO_Biological_Process_2023,KEGG_2021_Human] [--method gsea,ora] [--top-n 300] [--programs case_]
  python scripts/enrich.py --results out/results --out out/enrich --de-csv de.csv [--lfc-col log2FoldChange --padj-col padj]
Writes <set>_<method>.csv (every term, with Program column) and <set>_<method>_top5.csv.
"""
import argparse
from pathlib import Path

import gseapy as gp
import pandas as pd

from results_io import load_W


def de_sets(path, lfc, padj, cut):
    de = pd.read_csv(path, index_col=0)
    de.index = de.index.astype(str).str.upper()
    sig = de[de[padj] <= cut]
    return {"DE_sig": sig.index.tolist(), "DE_up": sig.index[sig[lfc] > 0].tolist(), "DE_down": sig.index[sig[lfc] < 0].tolist()}


def run(W, gene_sets, name, methods, top_n, min_size, max_size, threads, seed):
    out = {}
    for m in methods:
        rows = []
        for p in W.columns:
            rnk = W[p].sort_values(ascending=False)
            try:
                if m == "gsea":
                    res = gp.prerank(rnk=rnk, gene_sets=gene_sets, min_size=min_size, max_size=max_size,
                                     permutation_num=1000, threads=threads, seed=seed, outdir=None, verbose=False).res2d
                else:
                    res = gp.enrichr(gene_list=rnk.index[:top_n].tolist(), gene_sets=gene_sets,
                                     background=W.index.tolist(), outdir=None, cutoff=1.0).res2d
            except Exception as e:  # one failing program (e.g. no overlap) should not kill the batch
                print(f"[{name} {m}] {p}: {e}")
                continue
            if res is not None and len(res):
                rows.append(res.assign(Program=p))
        if not rows:
            print(f"[{name} {m}] no results")
            continue
        df = pd.concat(rows, ignore_index=True)
        q = "FDR q-val" if m == "gsea" else "Adjusted P-value"
        df = df.sort_values(["Program", q])
        out[m] = df
        n_sig = (df[q].astype(float) <= 0.05).groupby(df["Program"]).sum()
        print(f"[{name} {m}] significant terms (q<=0.05) per program:\n{n_sig.to_string()}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--h5ad", help="to map Ensembl IDs to symbols")
    p.add_argument("--symbol-col")
    p.add_argument("--library", default="GO_Biological_Process_2023", help="comma list of Enrichr names or .gmt paths")
    p.add_argument("--de-csv", help="DE table (gene index) to use as the reference instead of --library")
    p.add_argument("--lfc-col", default="log2FoldChange")
    p.add_argument("--padj-col", default="padj")
    p.add_argument("--padj", type=float, default=0.05)
    p.add_argument("--method", default="gsea,ora")
    p.add_argument("--top-n", type=int, default=300, help="genes per program for ORA")
    p.add_argument("--programs", help="only programs whose name starts with this, e.g. case_")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=6)
    a = p.parse_args()

    W = load_W(a.results, a.h5ad, a.symbol_col)
    W.index = W.index.astype(str).str.upper()  # Enrichr libraries are upper-case human symbols
    W = W.groupby(level=0).max()
    if a.programs:
        W = W[[c for c in W.columns if c.startswith(a.programs)]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    methods = a.method.split(",")

    if a.de_csv:
        refs = [(Path(a.de_csv).stem, de_sets(a.de_csv, a.lfc_col, a.padj_col, a.padj), 5, 5000)]
    else:
        refs = [(Path(lib).stem if lib.endswith(".gmt") else lib, lib, 15, 500) for lib in a.library.split(",")]
    for name, sets, lo, hi in refs:
        for m, df in run(W, sets, name, methods, a.top_n, lo, hi, a.threads, a.seed).items():
            df.to_csv(out / f"{name}_{m}.csv", index=False)
            df.groupby("Program").head(5).to_csv(out / f"{name}_{m}_top5.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
