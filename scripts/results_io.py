"""Load a run_deltanmf.py output folder for the post-hoc scripts."""
from pathlib import Path

import anndata as ad
import pandas as pd

SYMBOL_COLS = ("gene_name", "gene_symbol", "gene_symbols", "feature_name", "symbol", "gene")


def load_W(results, h5ad=None, symbol_col=None):
    """genes x programs. Ensembl-ID rows are mapped to symbols via a var column of the .h5ad when given."""
    d = Path(results)
    W = pd.read_csv(d / ("W_combined.csv" if (d / "W_combined.csv").exists() else "W.csv"), index_col=0)
    if h5ad and W.index.astype(str).str.startswith("ENS").mean() > 0.5:
        var = ad.read_h5ad(h5ad, backed="r").var
        col = symbol_col or next((c for c in SYMBOL_COLS if c in var.columns), None)
        if col is None:
            raise SystemExit(f"genes are Ensembl IDs; pass --symbol-col (var columns: {list(var.columns)})")
        sym = var[col].astype(str).reindex(W.index)
        W = W[sym.notna().values]
        W.index = sym.dropna().values
        W = W.groupby(level=0).max()  # several IDs -> one symbol
    return W


def load_H(results):
    """all cells x programs. Two-stage: control cells get 0 for case_* programs (they were never fit there)."""
    d = Path(results)
    if (d / "H.csv").exists():
        return pd.read_csv(d / "H.csv", index_col=0)
    H1 = pd.read_csv(d / "H_stage1.csv", index_col=0)
    H2 = pd.read_csv(d / "H_stage2.csv", index_col=0)
    return pd.concat([H1, H2]).fillna(0.0)[H2.columns]


def load_obs(h5ad, H):
    obs = ad.read_h5ad(h5ad, backed="r").obs
    missing = (~H.index.isin(obs.index)).sum()
    if missing:
        print(f"warning: {missing} result cells not in {h5ad}; they are dropped")
    return obs.reindex(H.index[H.index.isin(obs.index)])
