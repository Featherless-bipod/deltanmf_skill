---
name: deltanmf
description: Run DeltaNMF (one-stage or two-stage case-control neural NMF) on single-cell RNA-seq data in .h5ad format to find baseline (control) gene programs and case-specific gene programs. Use when the user wants gene programs, NMF, cNMF-style factorization, perturbation/Perturb-seq or case-vs-control program discovery, or mentions DeltaNMF. Handles data inspection, control/perturbed cell labeling from guide calls, choosing one- vs two-stage, picking K (auto or user-given, split 1:2 control:case), GPU job submission with run-time/memory/IO estimates, post-hoc analysis (GSEA/ORA vs GO or KEGG, DE with regression/logistic/permutation tests, matching programs to perturbations or DE signatures, UMAP/t-SNE/heatmap plots), and a live process map of the analysis plan.
---

# DeltaNMF

DeltaNMF factorizes expression into gene programs. **Stage 1** learns `K1` baseline programs on
control cells. **Stage 2** keeps those fixed and learns `K2` extra programs that only case cells need.
The package lives in `deltanmf/` (do not edit it). You drive it with the scripts in `scripts/`.
All paths below are relative to this skill's folder.

## Setup (once)

Always install into a dedicated environment, never the user's base Python: the pinned numpy that torch, scanpy and gseapy need often clashes with what is already installed. The setup script's venv reuses packages the user already has, so it only downloads what is missing.
```bash
bash scripts/setup_env.sh            # creates .venv/ (reusing installed packages), installs only missing requirements, runs pip check
source .venv/bin/activate            # do this before every command below
```
- If `.venv/` already exists, just activate it. Rerunning the setup script is safe.
- If the setup script fails on torch (no wheel for the newest Python), rerun it with an older interpreter: `PYTHON=python3.11 bash scripts/setup_env.sh`.
- To reuse a conda env's packages, create the venv from that env's Python: `PYTHON=$(conda run -n <env> which python) bash scripts/setup_env.sh`.
- If `pip check` reports a conflict, or the skill breaks after the user upgrades packages in their own environment, rerun the setup script. If that does not fix it, delete `.venv/` and rerun with `ISOLATED=1 bash scripts/setup_env.sh`: a fresh venv that ignores installed packages (downloads everything). Never "fix" a conflict by installing into base Python.
- If the setup script prints `cuda False` on a GPU machine, the reused torch is a CPU build: rerun with `ISOLATED=1`.

A CUDA GPU is optional but much faster. Without one, everything runs on CPU. On a cluster, run the setup script once on a GPU node, or on a login node with the same CUDA. `submit.py` activates `.venv/` in the job automatically.

## Output layout

Put everything for one analysis under a single `<outdir>` (ask the user where; default `deltanmf_out/<data name>` next to the data):
```
<outdir>/
  pipeline.json / .md / .html   process map (scripts/pipeline_map.py)
  data/        derived inputs, e.g. make_condition.py output .h5ad
  kselect/     kselect_stage{1,2,all}.json            (K sweeps)
  results/     DeltaNMF outputs (table in step 5)
  logs/        .sbatch files and job logs              (submit.py --log-dir <outdir>/logs)
  posthoc/     enrich/, enrich_de/, de/, de_usage/, stats/   (reference/posthoc.md)
  figures/     embeddings, heatmaps, overlap, volcano PNGs
  SUMMARY.md   final report (step 7)
  report.html  interactive explorer of everything above (scripts/report.py, step 7)
```

## Process map (required)

Keep a visual map of the plan and progress for the whole analysis. The user should always be able to see what you propose, why, and which step you are on.

1. **Before step 1**, create it:
   `python scripts/pipeline_map.py init <outdir> --data <data.h5ad> --goal "<user's question>"`
2. **After inspecting (step 1), fill in the whole proposal** before running anything heavy. Add one `--note` per decision to every step:
   - `treatment`: control/case labels and how they were found, layer, gene filter, normalization (unit-variance scaling inside the model), and any subsetting.
   - `mode`: one- or two-stage, and why.
   - `k_select`: user-given K, or the sweep (grid, stage) → picked K → split `--ratio` → K1/K2.
   - `resources`: GPU, estimate, minibatch/hybrid flags.
   - `run`: the exact K1/K2/flags passed to the model.
   - `posthoc`: the planned analyses (add each as its own step).

   Example:
   `python scripts/pipeline_map.py set <outdir> k_select --note "sweep all cells K=10..60 → pick K at stability peak → split 1:2 → K1, K2"`
3. **Update it at every transition.**
   - `--status running` when a step starts.
   - `--status waiting` when you need the user's confirmation.
   - `--status done --output <path>` when a step finishes. Add `--note` with the actual result (e.g. "K=30 → K1=10, K2=20").
   - Use `skipped` or `failed` as they happen.
   - `--replace-notes` swaps a proposal for the final decision.
4. **Show the printed text map** each time you ask the user to confirm something, and at the end. Mention `pipeline.html` (open it in a browser) and `pipeline.md` (Mermaid; renders on GitHub or VS Code).

## Workflow

Do the steps in order. Show the user what you found at each step and confirm your choices before the full run (step 4), since it can take hours.

### 1. Inspect the data

```bash
python scripts/inspect_data.py <data.h5ad> [--layer <layer>]
```
Read the JSON and decide:

- **Condition column and control label** (`--condition-key`, `--ntc-key`): use `obs_candidate_columns`, where `control_like_values` lists likely controls (NTC, non-targeting, DMSO, vehicle, WT...). If more than one column or label fits, ask the user.
- **Guide calls instead of a condition column** (Perturb-seq): a column with many labels such as `called_guides` (`nt_g3`, `TTN_g1,FLNC_g2`) shows `control_like_values`, `control_like_cells`, `multi_label_cells`. Build condition columns from it:
  ```bash
  python scripts/make_condition.py <data.h5ad> <outdir>/data/<name>_cond.h5ad --guide-col called_guides [--control-regex '^(nt|st)[_-]']
  ```
  This adds `condition` (control / perturbed / unassigned) and `target` (gene, `multi`, `control`). Use the new file with `--condition-key condition --ntc-key control --case-key perturbed`. Look at the printed target list: short unrecognized prefixes (e.g. `st_g1` = safe-targeting?) may be controls. Ask the user, then rerun with `--control-regex`.
- **Case cells** (`--case-key`): by default every non-control cell is a case cell. If the column has several case groups (for example many perturbations), ask whether to pool them or run one case label at a time.
- **Matrix**: DeltaNMF needs non-negative values. If `has_negative` is true (scaled data), find a raw-count layer in `layers` and pass `--layer`. Integer values mean raw counts, which is the preferred input. The pipeline scales each gene to unit variance by itself.
- **Memory**: `dense_float32_gb_all_cells` is the dense size of the full matrix. Everything is loaded densely into RAM. If it is close to the machine's RAM, subset the cells or genes (for example to HVGs) before running. If it is more than about 40% of `gpu.free_gb`, add `--minibatch-ntc` and `--hybrid-memory` in step 4.
- **Foundation-model regularization** (`--fm`): only offer it if `fm_resources_present` is true for scgpt or transcriptformer AND `frac_var_names_ensembl` is about 1. Otherwise use `--fm none` (the default). Building these resources is described in `resources/README.md`.

### 2. One-stage or two-stage?

- **Two-stage** if there is a control group and at least one case group, and the user wants to know what is new or different in the cases. This is the main use of DeltaNMF.
- **One-stage** if there is no meaningful control/case split, or the user only wants programs for one population. Then use all the cells of interest as the "control" group.
- Stage 1 needs enough control cells to learn programs. If there are fewer than about 300 control cells, or fewer than about 20× the planned K1, warn the user that the baseline programs will be noisy.

### 3. Choose K1, then K2

If the user gives K, use it: either both numbers (`--k1/--k2`) or one total, which `run_deltanmf.py --k-total K` splits control:case by `--ratio` (default `1:2`, so K=30 gives K1=10, K2=20). Otherwise choose it from the data:

**Quick (default when the user just wants a result):** one sweep on all cells, auto-picked and split:
```bash
python scripts/select_k.py ... --stage all --k1-grid 10,15,20,30,45,60 --ratio 1:2 --out <outdir>/kselect
```
The JSON has `recommended_K`, `recommended_k1`, `recommended_k2`. If `extend_grid` is true, the best K was at the top of the grid: extend it and rerun. Every stage's JSON also has `recommended_K` from the same rule as below, but check it against the curves.

**Careful (per-stage), when the user wants the best split rather than a fixed ratio:**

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

**On a cluster / chosen GPU** (works for `select_k.py` too): wrap the command with `scripts/submit.py`.
```bash
# estimate only: GPU memory, host RAM, compute time, read/transfer time, output size, chosen GPU
python scripts/submit.py --gpu auto --allowed-gpus a100-80,l40s,t4 --estimate [--data-remote --net-mbps 50] -- \
    python scripts/run_deltanmf.py --mode twostage ...
# submit to SLURM (writes <outdir>/logs/<job>.sbatch first; --dry-run to only write it)
python scripts/submit.py --gpu a100-80 --partition <p> --account <a> --log-dir <outdir>/logs [--setup "module load cuda"] -- \
    python scripts/run_deltanmf.py ...
# no scheduler: run in this shell, log to logs/<job>.log
python scripts/submit.py --scheduler local -- python scripts/run_deltanmf.py ...
```
- `--gpu`: `auto` (smallest GPU in `--allowed-gpus` with enough memory), `cpu`, or one of t4, v100, a10, a5000, a6000, l4, l40s, a100-40, a100-80, h100, h200, b200. Ask the user what their cluster has. GRES names differ between clusters: pass `--gres gpu:<name>:1` if the default `gpu:<type>:1` is wrong.
- Default walltime is 2× the estimate (at least 1 h), and default memory is 1.5× the RAM estimate. Override with `--time` and `--mem`.
- When asked about run time or I/O, report the estimate JSON. `est_transfer_minutes` is only nonzero with `--data-remote` (the .h5ad still has to be copied up). The estimate is order-of-magnitude (FLOP count at 30% of peak). For a firmer number, time a `--max-iter 200` run and scale linearly to `--max-iter`. A `warning` field means the job will not fit: add `--minibatch-ntc --hybrid-memory` or subset genes/cells.
- Run each submission as its own command, `.venv/bin/python scripts/submit.py ...`, with no `cd`, `&&` chain or redirect, so the user's permission and sandbox rules can match it.
- **If submission is blocked** (a permission denial, a sandbox error, `Unable to contact slurm controller`, munge `Failed to connect`, `Operation not permitted`, or `Permission denied` on the log dir): do not retry in a loop or try to get around the sandbox. Show the user the settings snippet from README.md, section "Cluster (SLURM) setup for Claude Code", and offer to merge it into `.claude/settings.local.json` in their working folder (never replace existing lists). Retry only after they approve. If they decline, rerun with `--dry-run` and give them `! sbatch <outdir>/logs/<job>.sbatch` to submit it themselves.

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

### 6. Post-hoc analysis (offer these after a run)

Read `reference/posthoc.md` before running any of these. It has the commands, method choices, outputs and interpretation pitfalls for:
- **Pathway matching:** GSEA/ORA against GO (default) or KEGG (smaller), `scripts/enrich.py`.
- **Perturbation ↔ program matching (regulator identification):** `scripts/program_stats.py`, Mann-Whitney (`mwu`, default) or limma moderated t (`--method limma`). Pick the method with the "Which test" table in `reference/posthoc.md` section 2.
- **Differential expression** on genes or program usage: Wilcoxon, t-test, multivariable regression (OLS with covariates), logistic likelihood-ratio test, permutation t-test. `scripts/de.py`.
- **Matching programs to a DE / disease signature:** `scripts/enrich.py --de-csv`.
- **Plots:** UMAP/t-SNE/PCA, usage heatmaps, program overlap, volcano. `scripts/plots.py`.

### 7. Summarize

Write `<outdir>/SUMMARY.md`, mark `report` done in the process map, and show the user the final map plus the summary. The summary should contain:
- **Data and decisions:** cells and genes used, control/case definition, mode, K1/K2 and how they were chosen, run flags.
- **Programs:** one line per program with its top ~10 genes and best pathway hit, if enrichment was run. List `case_*` programs first.
- **Perturbation hits:** top groups (candidate regulators) per program from program_stats, naming the method, reference and FDR column used, and baseline programs whose usage shifts in the cases.
- **Files:** an index of the outputs written (follow the layout above), each with a one-line description.
- **Caveats:** small control group, weak case signal (`case_rel_error ≈ control_rel_error`), redundant programs, and quick-test runs (`--max-iter` below the default).

Then build the interactive explorer, a single offline HTML file:
```bash
python scripts/report.py --deltanmf-outdir <outdir> [--annotations <program_names.json>]   # writes <outdir>/report.html
```
- It reads everything in the output layout above: W/H, the .h5ad in `data/`, `SUMMARY.md`, `pipeline.json`, K sweeps, `posthoc/` results and `figures/*.png`. Panels with no data are left out.
- Its Summary tab has a **Data Inputs** table listing every input it used and every one it could still use. Point the user to that table; adding a missing input (for example running enrich.py or program_stats.py) and rerunning report.py adds its panels.
- Regulator panels show up to two regulator tables: program_stats limma runs first, then de.py `--results` runs, then program_stats Mann-Whitney runs. To show both program_stats methods, write the second run to its own folder, e.g. `--out <outdir>/posthoc/stats_limma`.
- Rerun report.py after any later post-hoc step, so the report stays current.

## Rules

- Keep the process map current. Never start a heavy step (K sweep, full run, submission) before its plan is in the map and the user has seen it.
- Do not modify anything in `deltanmf/`. If something there seems to need changing, tell the user and stop.
- Never pick the condition column, control label, or case grouping silently when it is ambiguous. Ask.
- Cite: Karpurapu, Gersbach & Singh (2026), *DeltaNMF*, bioRxiv, doi:10.64898/2026.01.22.701049.
