"""Inspect an .h5ad before running DeltaNMF. Prints a JSON report for the agent to read.

Usage: python scripts/inspect_data.py data.h5ad [--layer LAYER]
"""
import argparse
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

CONTROL_PAT = re.compile(r"ntc|non.?target|control|ctrl|safe|negative|scramble|untreated|vehicle|dmso|mock|^wt$|wild.?type|^nt[_-]|^nt$", re.I)
REPO = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("h5ad")
    p.add_argument("--layer", default=None)
    a = p.parse_args()

    adata = ad.read_h5ad(a.h5ad, backed="r")
    n_cells, n_genes = adata.shape

    # sample rows so this stays fast on big files
    idx = np.sort(np.random.default_rng(0).choice(n_cells, min(n_cells, 2000), replace=False))
    X = adata.layers[a.layer] if a.layer else adata.X
    Xs = X[idx]
    Xs = Xs.toarray() if sp.issparse(Xs) else np.asarray(Xs)
    nz = Xs[Xs != 0]

    obs_cols = {}
    for c in adata.obs.columns:
        vc = adata.obs[c].astype(str).value_counts()
        if len(vc) <= 50:
            obs_cols[c] = {
                "n_unique": int(len(vc)),
                "counts": {k: int(v) for k, v in vc.items()},
                "control_like_values": [k for k in vc.index if CONTROL_PAT.search(k)],
            }
        elif adata.obs[c].dtype == object or str(adata.obs[c].dtype) == "category":
            # many labels (e.g. per-guide calls): summarize; derive a condition with scripts/make_condition.py
            ctrl = [k for k in vc.index if all(CONTROL_PAT.search(g.strip()) for g in k.split(","))]
            obs_cols[c] = {
                "n_unique": int(len(vc)),
                "top_counts": {k: int(v) for k, v in vc.head(10).items()},
                "control_like_values": ctrl[:20],
                "control_like_cells": int(vc[ctrl].sum()),
                "multi_label_cells": int(vc[[k for k in vc.index if "," in k]].sum()),
            }

    var = np.asarray(adata.var_names).astype(str)
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gpu = {"name": torch.cuda.get_device_name(0), "free_gb": round(free / 1e9, 1), "total_gb": round(total / 1e9, 1)}
    except Exception:
        pass

    report = {
        "n_cells": int(n_cells),
        "n_genes": int(n_genes),
        "layers": list(adata.layers.keys()),
        "matrix": {
            "sparse": bool(sp.issparse(X)),
            "dtype": str(Xs.dtype),
            "has_negative": bool((Xs < 0).any()),
            "integer_valued": bool(np.allclose(nz, np.round(nz))) if nz.size else True,
            "max": float(Xs.max()),
            "frac_nonzero": round(float(nz.size / Xs.size), 4),
            "median_counts_per_cell": float(np.median(Xs.sum(1))),
        },
        "var_names_example": var[:5].tolist(),
        "frac_var_names_ensembl": round(float(np.mean([v.startswith("ENS") for v in var])), 3),
        "obs_candidate_columns": obs_cols,
        "dense_float32_gb_all_cells": round(n_cells * n_genes * 4 / 1e9, 2),
        "gpu": gpu,
        "fm_resources_present": {
            m: (REPO / "resources" / m / "S_E_relu.npy").exists() and (REPO / "resources" / m / "genes_order.json").exists()
            for m in ("scgpt", "transcriptformer")
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
