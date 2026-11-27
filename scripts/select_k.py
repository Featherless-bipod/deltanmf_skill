"""Sweep K for DeltaNMF stage 1 (control programs) and stage 2 (case-specific programs).

For each K: run several random-seed NMF replicates (deltanmf.nmf_torch.nmf_gpu_minibatch) on a
cell subsample, then report
  - stability: silhouette of KMeans-clustered program vectors pooled across replicates (cNMF, Kotliar 2019)
  - rel_error: ||X - WH||^2 / ||X||^2 (H refit by NNLS), mean over replicates
Stage 2 mirrors api.run_twostage_deltanmf: project case cells onto the stage-1 programs and
sweep K on the non-negative residual.

Usage:
  python scripts/select_k.py --h5ad data.h5ad --condition-key condition --ntc-key NTC \
      --stage 1 --k1-grid 5,10,15,20,30,40 --out kselect/
  python scripts/select_k.py ... --stage 2 --k1 20 --k2-grid 2,5,10,15,20 --out kselect/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deltanmf import pipeline_utils, preprocessing  # noqa: E402
from deltanmf.io import h5ad_to_npy  # noqa: E402
from deltanmf.nmf_torch import nmf_gpu_minibatch  # noqa: E402


def sweep(X, grid, n_reps, epochs, seed, label):
    xnorm = float((X ** 2).sum())
    rows = []
    for k in grid:
        if k >= min(X.shape):
            print(f"[{label}] skip K={k}: exceeds matrix rank bound {min(X.shape)}", flush=True)
            continue
        Ws, errs = [], []
        for r in range(n_reps):
            W, _, _ = nmf_gpu_minibatch(X, k=k, epochs=epochs, batch_size=X.shape[1], seed=seed + 1000 * r, tol=1e-6, return_H=False)
            H = pipeline_utils.solve_H_pi_then_cd(X, W, random_state=seed)  # MU's own H is under-fit; refit as the pipeline does
            errs.append(float(((X - W @ H) ** 2).sum()) / xnorm)
            Ws.append(W.T)
        M = np.vstack(Ws)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(M)
        stab = float(silhouette_score(M, labels)) if k > 1 else 1.0
        rows.append({"K": int(k), "stability": round(stab, 4), "rel_error": round(float(np.mean(errs)), 5)})
        print(f"[{label}] K={k:>3}  stability={stab:.3f}  rel_error={np.mean(errs):.4f}", flush=True)
    return rows


def subsample(X, n, rng):
    return X if X.shape[1] <= n else X[:, np.sort(rng.choice(X.shape[1], n, replace=False))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5ad", required=True)
    p.add_argument("--condition-key", required=True)
    p.add_argument("--ntc-key", required=True)
    p.add_argument("--case-key", default=None)
    p.add_argument("--layer", default=None)
    p.add_argument("--stage", choices=["1", "2"], required=True)
    p.add_argument("--k1-grid", default="5,10,15,20,30,40")
    p.add_argument("--k1", type=int, help="chosen stage-1 K (required for --stage 2)")
    p.add_argument("--k2-grid", default="2,5,10,15,20,30")
    p.add_argument("--min-cells", type=int, default=10)
    p.add_argument("--max-cells", type=int, default=10000, help="cells subsampled per condition for the sweep")
    p.add_argument("--n-reps", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.stage == "2" and a.k1 is None:
        p.error("--stage 2 needs --k1")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    X_ntc, X_case, genes, _, _ = h5ad_to_npy(a.h5ad, a.ntc_key, a.condition_key, a.case_key, a.layer)
    X_ntc, X_case = subsample(X_ntc, a.max_cells, rng), subsample(X_case, a.max_cells, rng)
    # same gene filter + normalization defaults as api.run_twostage_deltanmf (USE_UNITVAR=True)
    X_ntc, X_case, genes, info = preprocessing.load_data_twostage_no_se(X_ntc, X_case, genes, min_cells=a.min_cells)
    X_ntc = pipeline_utils.apply_normalization(X_ntc, False, False, True, 1e6)
    X_case = pipeline_utils.apply_normalization(X_case, False, False, True, 1e6)
    print(f"genes after filter: {len(genes)}  control cells: {X_ntc.shape[1]}  case cells: {X_case.shape[1]}", flush=True)

    if a.stage == "1":
        grid = [int(k) for k in a.k1_grid.split(",")]
        result = {"stage": 1, "rows": sweep(X_ntc, grid, a.n_reps, a.epochs, a.seed, "stage1")}
    else:
        W_ntc, _, _ = nmf_gpu_minibatch(X_ntc, k=a.k1, epochs=a.epochs, batch_size=X_ntc.shape[1], seed=a.seed, tol=1e-6, return_H=False)
        H = pipeline_utils.solve_H_pi_then_cd(X_case, W_ntc, random_state=a.seed)
        R = np.maximum(0.0, X_case - W_ntc @ H).astype(np.float32)
        resid_frac = float((R ** 2).sum() / (X_case ** 2).sum())
        # how much worse controls' own programs explain case cells than control cells
        Hc = pipeline_utils.solve_H_pi_then_cd(X_ntc, W_ntc, random_state=a.seed)
        ctrl_err = float(((X_ntc - W_ntc @ Hc) ** 2).sum() / (X_ntc ** 2).sum())
        case_err = float(((X_case - W_ntc @ H) ** 2).sum() / (X_case ** 2).sum())
        print(f"stage-1 programs: rel_error on control={ctrl_err:.4f}, on case={case_err:.4f}; "
              f"positive-residual energy fraction={resid_frac:.4f}", flush=True)
        R = R[(R > 0).sum(1) > 0]  # drop all-zero genes
        grid = [int(k) for k in a.k2_grid.split(",")]
        result = {"stage": 2, "k1": a.k1, "control_rel_error": round(ctrl_err, 5), "case_rel_error": round(case_err, 5),
                  "residual_energy_fraction": round(resid_frac, 5), "rows": sweep(R, grid, a.n_reps, a.epochs, a.seed, "stage2")}

    path = out / f"kselect_stage{a.stage}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
