---
name: deltanmf
description: Run DeltaNMF (one-stage or two-stage case-control neural NMF) on single-cell RNA-seq data in .h5ad format to find baseline (control) gene programs and case-specific gene programs. Use when the user wants gene programs, NMF, cNMF-style factorization, perturbation/Perturb-seq or case-vs-control program discovery, or mentions DeltaNMF. Handles data inspection, choosing one- vs two-stage, picking K for each stage, and running the model.
---

# DeltaNMF

DeltaNMF factorizes expression into gene programs. **Stage 1** learns `K1` baseline programs on
control cells. **Stage 2** keeps those fixed and learns `K2` extra programs that only case cells need.
The package lives in `deltanmf/` (do not edit it). You drive it with the scripts in `scripts/`.
All paths below are relative to this skill's folder.

## Setup (once)

```bash
pip install -r requirements.txt
```
A CUDA GPU is optional but much faster. Without one, everything runs on CPU.

## Workflow

Do the steps in order. Show the user what you found at each step and confirm your choices before the full run (step 4), since it can take hours.

### 1. Inspect the data

```bash
python scripts/inspect_data.py <data.h5ad> [--layer <layer>]
```
Read the JSON and decide:

- **Condition column and control label** (`--condition-key`, `--ntc-key`): use `obs_candidate_columns`, where `control_like_values` lists likely controls (NTC, non-targeting, DMSO, vehicle, WT...). If more than one column or label fits, ask the user.
- **Case cells** (`--case-key`): by default every non-control cell is a case cell. If the column has several case groups (for example many perturbations), ask whether to pool them or run one case label at a time.
- **Matrix**: DeltaNMF needs non-negative values. If `has_negative` is true (scaled data), find a raw-count layer in `layers` and pass `--layer`. Integer values mean raw counts, which is the preferred input. The pipeline scales each gene to unit variance by itself.
- **Memory**: `dense_float32_gb_all_cells` is the dense size of the full matrix. Everything is loaded densely into RAM. If it is close to the machine's RAM, subset the cells or genes (for example to HVGs) before running. If it is more than about 40% of `gpu.free_gb`, add `--minibatch-ntc` and `--hybrid-memory` in step 4.
- **Foundation-model regularization** (`--fm`): only offer it if `fm_resources_present` is true for scgpt or transcriptformer AND `frac_var_names_ensembl` is about 1. Otherwise use `--fm none` (the default). Building these resources is described in `resources/README.md`.

### 2. One-stage or two-stage?

- **Two-stage** if there is a control group and at least one case group, and the user wants to know what is new or different in the cases. This is the main use of DeltaNMF.
- **One-stage** if there is no meaningful control/case split, or the user only wants programs for one population. Then use all the cells of interest as the "control" group.
- Stage 1 needs enough control cells to learn programs. If there are fewer than about 300 control cells, or fewer than about 20× the planned K1, warn the user that the baseline programs will be noisy.

### 3. Choose K1, then K2

The sweep subsamples up to `--max-cells` cells per group (default 10000) and runs `--n-reps` random restarts per K.

**Stage 1 (K1):**
```bash
python scripts/select_k.py --h5ad <data.h5ad> --condition-key <col> --ntc-key <ctrl> [--case-key <case>] [--layer <l>] \
    --stage 1 --k1-grid 5,10,15,20,30,40,50 --out <outdir>/kselect
```
Each K gets two numbers:
- `stability`: how reproducible the programs are across restarts (silhouette score, higher is better)
- `rel_error`: reconstruction error (lower is better; it always falls as K grows)

Pick K1 at a **local peak in stability**, or just before stability drops sharply, where the error curve has started to flatten. If several K tie, take the smaller one. If the best K is at the top of the grid, extend the grid and run again. Typical scRNA-seq K1 is 10–40.

**Stage 2 (K2)**, using the K1 you chose:
```bash
python scripts/select_k.py ... --stage 2 --k1 <K1> --k2-grid 2,5,10,15,20,30 --out <outdir>/kselect
```
First read the diagnostics line:
- `case_rel_error` close to `control_rel_error` (within about 2–3%) means the baseline programs already explain the case cells well. Case-specific signal is weak, so use a small K2 (2–5) and tell the user that few new programs are expected.
- `case_rel_error` clearly higher means there is real case-specific structure. Choose K2 from the stage-2 rows with the same stability and error rule as for K1.

K2 is usually smaller than or equal to K1. Report both curves to the user (a small table is enough) with your recommendation, then confirm.

### 4. Run

```bash
# two-stage
python scripts/run_deltanmf.py --mode twostage --h5ad <data.h5ad> --condition-key <col> --ntc-key <ctrl> \
    [--case-key <case>] [--layer <l>] --k1 <K1> --k2 <K2> --out <outdir>/results \
    [--fm scgpt|transcriptformer] [--minibatch-ntc] [--hybrid-memory]
# one-stage
python scripts/run_deltanmf.py --mode onestage ... --k1 <K> --out <outdir>/results
```
Other options: `--min-cells` (gene filter, default 10), `--max-iter` (default 10000), `--rel-alpha` (FM strength, default 0.05), `--lr`.
For a quick test before the real run, use `--max-iter 200`.

### 5. Outputs (in `--out`)

| file | content |
|---|---|
| `W_stage1.csv` / `W.csv` | genes × baseline programs (gene loadings) |
| `W_combined.csv` | genes × (baseline_* + case_*) programs |
| `H_stage1.csv` / `H.csv` | control cells × baseline programs (usage) |
| `H_stage2.csv` | case cells × (baseline_* + case_*) programs |
| `run_config.json` | all arguments used, plus gene filter counts |

To read the results: the top genes per column of `W` define each program. `case_*` programs are new in the cases. If a `baseline_*` program has a different average usage in `H_stage2` than in `H_stage1`, that shared program is used more or less in the cases. Top 20 genes per program:
```python
import pandas as pd
W = pd.read_csv("<out>/W_combined.csv", index_col=0)
top = {p: W[p].nlargest(20).index.tolist() for p in W.columns}
```

## Rules

- Do not modify anything in `deltanmf/`. If something there seems to need changing, tell the user and stop.
- Never pick the condition column, control label, or case grouping silently when it is ambiguous. Ask.
- Cite: Karpurapu, Gersbach & Singh (2026), *DeltaNMF*, bioRxiv, doi:10.64898/2026.01.22.701049.
