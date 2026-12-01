"""CLI over deltanmf.api. Writes the same output files as arc/example_scripts/run_*.py.

Usage:
  python scripts/run_deltanmf.py --mode twostage --h5ad data.h5ad --condition-key condition \
      --ntc-key NTC --k1 20 --k2 10 --out results/ [--fm scgpt|transcriptformer]
  python scripts/run_deltanmf.py --mode onestage ... --k1 20 --out results/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from deltanmf.api import run_onestage_deltanmf, run_twostage_deltanmf  # noqa: E402
from deltanmf.io import h5ad_to_npy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["onestage", "twostage"], required=True)
    p.add_argument("--h5ad", required=True)
    p.add_argument("--condition-key", required=True)
    p.add_argument("--ntc-key", required=True)
    p.add_argument("--case-key", default=None, help="default: all non-control cells are case")
    p.add_argument("--layer", default=None)
    p.add_argument("--k1", type=int, help="stage-1 / control program count")
    p.add_argument("--k-total", type=int, help="instead of --k1/--k2: total K, split by --ratio (twostage)")
    p.add_argument("--ratio", default="1:2", help="control:case split for --k-total")
    p.add_argument("--k2", type=int, help="stage-2 / case-specific program count (twostage)")
    p.add_argument("--min-cells", type=int, default=10)
    p.add_argument("--fm", choices=["none", "scgpt", "transcriptformer"], default="none")
    p.add_argument("--rel-alpha", type=float, default=0.05, help="FM regularization strength (ignored if --fm none)")
    p.add_argument("--max-iter", type=int, default=10000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--minibatch-ntc", action="store_true", help="minibatch stage-1 fitting (large control sets)")
    p.add_argument("--hybrid-memory", action="store_true", help="memory-aware stage-2 solver (large case sets)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.k_total:
        if a.mode == "onestage":
            a.k1 = a.k_total
        else:
            c, s = (float(x) for x in a.ratio.split(":"))
            a.k1 = max(1, round(a.k_total * c / (c + s)))  # same rule as select_k.split_k
            a.k2 = max(1, a.k_total - a.k1)
        print(f"K split: k1={a.k1} k2={a.k2}", flush=True)
    if a.k1 is None:
        p.error("need --k1 or --k-total")
    if a.mode == "twostage" and a.k2 is None:
        p.error("--mode twostage needs --k2")

    use_fm = a.fm != "none"
    S_E = S_E_genes = None
    if use_fm:
        S_E = REPO / "resources" / a.fm / "S_E_relu.npy"
        S_E_genes = REPO / "resources" / a.fm / "genes_order.json"
        for f in (S_E, S_E_genes):
            if not f.exists():
                sys.exit(f"Missing FM resource {f}; see resources/README.md or rerun with --fm none")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X_ntc, X_case, genes, ntc_bc, case_bc = h5ad_to_npy(a.h5ad, a.ntc_key, a.condition_key, a.case_key, a.layer)
    alpha = a.rel_alpha if use_fm else 0.0

    if a.mode == "onestage":
        res = run_onestage_deltanmf(
            X_control=X_ntc, gene_names=genes, S_E_PATH=S_E, S_E_GENES_PATH=S_E_genes,
            K=a.k1, MIN_CELLS=a.min_cells, rel_alpha=alpha, max_iter=a.max_iter, lr=a.lr,
            use_minibatch_ntc=a.minibatch_ntc, use_fm=use_fm, control_barcodes=ntc_bc,
        )
        g, names = res["gene_names_aligned"], [f"program_{i}" for i in range(res["W"].shape[1])]
        pd.DataFrame(res["H"].T, index=res["control_cell_ids"], columns=names).to_csv(out / "H.csv")
        pd.DataFrame(res["W"], index=g, columns=names).to_csv(out / "W.csv")
    else:
        res = run_twostage_deltanmf(
            X_ntc, X_case, genes, S_E, S_E_genes, K_stage1=a.k1, K_stage2=a.k2, MIN_CELLS=a.min_cells,
            use_fm=use_fm, stage1_rel_alpha=alpha, stage2_rel_alpha=alpha, stage2_rel_gamma=0.0,
            stage1_max_iter=a.max_iter, stage2_max_iter=a.max_iter, lr=a.lr,
            stage1_use_minibatch_ntc=a.minibatch_ntc, stage2_use_hybrid_memory=a.hybrid_memory,
            ntc_barcodes=ntc_bc, specific_barcodes=case_bc,
        )
        g = res["gene_names_aligned"]
        base = [f"baseline_{i}" for i in range(res["W_stage1"].shape[1])]
        case = [f"case_{i}" for i in range(res["W_stage2"].shape[1])]
        pd.DataFrame(res["H_stage1"].T, index=res["ntc_cell_ids"], columns=base).to_csv(out / "H_stage1.csv")
        pd.DataFrame(res["H_stage2"].T, index=res["specific_cell_ids"], columns=base + case).to_csv(out / "H_stage2.csv")
        pd.DataFrame(res["W_stage1"], index=g, columns=base).to_csv(out / "W_stage1.csv")
        pd.DataFrame(np.hstack([res["W_stage1"], res["W_stage2"]]), index=g, columns=base + case).to_csv(out / "W_combined.csv")

    (out / "run_config.json").write_text(json.dumps({**vars(a), "gene_filter_info": res["gene_filter_info"]}, indent=2, default=str))
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
