# DeltaNMF: A Two-Stage Neural NMF for Differential Gene Program Discovery
A lightweight Python implementation of (1) single-stage neural NMF and (2) a two-stage case-control NMF that separates baseline (control) programs from case-specific programs, with optional foundation model–informed gene-similarity regularization.

This repo can be used two ways:
- **[Part 1: As an agent skill](#part-1-use-as-an-agent-skill-claude-code-codex-etc)**: an AI coding agent (Claude Code, Codex, ...) runs the whole analysis for you, from data inspection to post-hoc reports.
- **[Part 2: Manually](#part-2-manual-use)**: call the `deltanmf` Python package yourself, starting from the example scripts.

---

## Overview
DeltaNMF is a neural-network reformulation of non-negative matrix factorization (NMF) designed for single-cell transcriptomics. It supports:

- **One-stage (control-only) factorization** to learn a baseline program dictionary
- **Two-stage (case-control) factorization** that learns baseline programs on controls, then learns additional case-specific programs on case cells while keeping baseline programs active
- **Optional gene-similarity regularization** via a precomputed gene–gene similarity matrix derived from transformer gene embeddings (e.g., scGPT or TranscriptFormer)

## Key Features
- **GPU acceleration:** consensus initialization + PyTorch optimization (when CUDA is available)
- **Interpretable gene programs:** returns `W` (genes × programs) and `H` (programs × cells)
- **Foundation-model regularization:** add a Laplacian penalty using precomputed gene–gene similarity (`S_E`) from scGPT or TranscriptFormer embeddings
- **Two-stage case-control modeling:** explicitly separates *shifted usage of shared programs* from *emergence of novel case-specific programs*

## Repository layout
```
deltanmf/          the DeltaNMF Python package (used by both parts)
example_scripts/   Part 2: editable example scripts and notebook for manual use
SKILL.md           Part 1: instructions the agent follows
AGENTS.md          points non-Claude agents at SKILL.md; rules for changing the repo
scripts/           Part 1: command-line tools the agent drives (also usable by hand)
reference/         Part 1: post-hoc analysis guide for the agent
resources/         test data (downloaded on first use) and foundation-model gene-similarity resources (both parts)
requirements.txt   Python dependencies (both parts)
```

---

# Part 1: Use as an agent skill (Claude Code, Codex, etc.)
This repo is an [Agent Skill](https://agentskills.io): `SKILL.md` tells the agent how to inspect your `.h5ad`, choose one- vs two-stage, sweep K for each stage, and run DeltaNMF via `scripts/`.

### Install
**Easiest: let your agent install it.** Paste this into Claude Code (for Codex, replace `~/.claude/skills` with `~/.codex/skills`):
```text
Install the DeltaNMF agent skill: clone https://github.com/Featherless-bipod/deltanmf_skill with --depth 1
into ~/.claude/skills/deltanmf (if it already exists, git pull instead), then run
bash ~/.claude/skills/deltanmf/scripts/setup_env.sh and tell me whether it succeeded.
If it fails on torch, rerun it with PYTHON=python3.11.
```
You may need to restart the agent before it picks up the new skill. You don't need to set up SLURM now: the first time a job submission is blocked, the agent shows you the settings it needs and asks before adding them (see [Cluster (SLURM) setup](#cluster-slurm-setup-for-claude-code)).

**Or by hand:**
```bash
# Claude Code
git clone --depth 1 https://github.com/Featherless-bipod/deltanmf_skill ~/.claude/skills/deltanmf
# Codex
git clone --depth 1 https://github.com/Featherless-bipod/deltanmf_skill ~/.codex/skills/deltanmf
bash ~/.claude/skills/deltanmf/scripts/setup_env.sh   # .venv that reuses installed packages, downloads only missing ones (or the Codex path)
```
For any other agent, clone the repo and point the agent at `SKILL.md` (`AGENTS.md` already does this). Then ask, for example: *"Run DeltaNMF on data/screen.h5ad."*

### What the agent does
Following `SKILL.md`, the agent:
1. **Inspects the data** (`scripts/inspect_data.py`): finds the control/case column, checks for raw counts, estimates memory. For Perturb-seq guide calls, it builds control/perturbed labels with `scripts/make_condition.py`.
2. **Chooses one- or two-stage** based on whether there is a control/case split.
3. **Chooses K1 and K2**, either from you or from a stability/error sweep (`scripts/select_k.py`).
4. **Runs DeltaNMF** (`scripts/run_deltanmf.py`), locally or as a SLURM GPU job with run-time and memory estimates (`scripts/submit.py`).
5. **Runs post-hoc analysis** on request: GSEA/ORA against GO or KEGG, differential expression, matching programs to perturbations (regulator identification, Mann-Whitney or limma) or DE signatures, UMAP/heatmap plots (see `reference/posthoc.md`).
6. **Writes a summary** (`SUMMARY.md`) and an interactive explorer (`report.html`, `scripts/report.py`), and keeps a live process map of the plan (`pipeline.html` / `pipeline.md`).

It asks you to confirm ambiguous choices (control label, case grouping) and the plan before any long run.

### The interactive report
`python scripts/report.py --deltanmf-outdir <outdir>` writes `<outdir>/report.html`, a single offline HTML file with three tabs:
- **Summary:** the analysis goal and pipeline, key numbers, `SUMMARY.md`, a perturbation × program regulator map, program similarity, pathway themes, gene DE and figures.
- **Programs:** for each program, its genes, cell states, regulators, ORA/GSEA and disease-signature hits.
- **Genes:** for each gene, the programs it loads on, its DE and its expression across cell states.

The **Data Inputs** table on the Summary tab lists every input the report understands: which ones fed this report, and where to get the rest.

| input | from |
|---|---|
| W, H, run config | `results/` (`run_deltanmf.py`) |
| expression, cell states | `data/*.h5ad` (`make_condition.py`) or `--h5ad` |
| analysis summary | `SUMMARY.md` |
| pipeline steps, K-selection chart | `pipeline.json` (`pipeline_map.py`), `kselect/*.json` (`select_k.py`) |
| regulators (up to two tests) | `posthoc/stats*/usage_stats.csv` (`program_stats.py`, Mann-Whitney or limma), `posthoc/*/de_all.csv` on programs (`de.py --results`), or `--limma` |
| pathways | `posthoc/enrich/*_ora.csv`, `*_gsea.csv` (`enrich.py`) |
| disease signature | `posthoc/enrich_de/*.csv` (`enrich.py --de-csv`) |
| gene DE | `posthoc/*/de_all.csv` on genes (`de.py`) |
| figures | `figures/*.png` (`plots.py`) |
| cNMF comparison | `posthoc/compare_cnmf/best_match.csv` |
| curated program names | `--annotations` JSON (CAD example: `resources/annotations/cad_programs.json`) |
| older runs | `--model-dir`, `--w-matrix`, `--h-matrix`, `--meta`, `--gene-de` |

### Cluster (SLURM) setup for Claude Code
Submitting jobs means the agent runs `python scripts/submit.py ...`, which calls `sbatch` itself, and then checks on jobs with `squeue` / `sacct`. Claude Code's defaults can get in the way:

- **Permission prompts.** Each of these commands asks for approval unless it is allowed.
- **The sandbox** (if you turned it on with `sandbox.enabled`) blocks the network and Unix-socket access that `sbatch` needs to reach the SLURM controller and munge. Typical errors: `Unable to contact slurm controller`, `munge ... Failed to connect`, or `Permission denied` when writing logs outside the project folder. Because `sbatch` runs *inside* `submit.py`, excluding `sbatch` alone is not enough. The `python scripts/submit.py` call itself has to run outside the sandbox.

Add the rules to `.claude/settings.local.json` in the folder you launch Claude Code from (just you, this project), or to `~/.claude/settings.json` (all projects). Merge them into any existing `allow` / `excludedCommands` lists rather than replacing them:
```json
{
  "permissions": {
    "allow": [
      "Bash(.venv/bin/python scripts/submit.py *)",
      "Bash(python scripts/submit.py *)",
      "Bash(sbatch *)",
      "Bash(squeue *)",
      "Bash(sacct *)"
    ]
  },
  "sandbox": {
    "excludedCommands": [
      ".venv/bin/python scripts/submit.py *",
      "python scripts/submit.py *",
      "sbatch *",
      "squeue *",
      "sacct *",
      "scancel *"
    ]
  }
}
```
- The `sandbox` block only matters if the sandbox is enabled. `excludedCommands` takes a command out of the sandbox but still goes through the permission prompts, so the `allow` rules are separate.
- `scancel` is left out of `allow` on purpose, so cancelling a job still asks you first.
- A sandbox exclusion only applies when *every* part of the command matches. A command chained as `source .venv/bin/activate && python scripts/submit.py ...`, or containing a `cd` or an output redirect, stays sandboxed. `SKILL.md` tells the agent to run `.venv/bin/python scripts/submit.py ...` as a standalone command for this reason.
- Rule paths are written as the agent types them. If it runs the skill by absolute path (e.g. `python ~/.claude/skills/deltanmf/scripts/submit.py`), add that form too.
- **Fallback that needs no configuration:** ask the agent to use `submit.py --dry-run`. It writes `<outdir>/logs/<job>.sbatch` without submitting, and you submit it yourself with `! sbatch <outdir>/logs/<job>.sbatch` in the Claude Code prompt.

Other agents (Codex, etc.) have their own sandbox and approval settings. The same applies there: allow network access, or approve these commands outside the sandbox.

---

# Part 2: Manual use

### Install
Clone the repo and install into a dedicated environment, not your base Python:
```bash
git clone --depth 1 https://github.com/Featherless-bipod/deltanmf_skill deltanmf && cd deltanmf
bash scripts/setup_env.sh        # creates .venv/ and installs only the requirements you don't already have
source .venv/bin/activate
```
The venv reuses packages already installed in the Python that creates it, so nothing is downloaded twice; anything new goes into `.venv/`, never into your base environment.
- To reuse a conda env: `PYTHON=$(conda run -n myenv which python) bash scripts/setup_env.sh`.
- To get a fully fresh environment instead (if a package you already have conflicts, or torch is a CPU build on a GPU machine), delete `.venv/` and run `ISOLATED=1 bash scripts/setup_env.sh`.

The example dataset (`resources/test_data.h5ad`, ~100 MB, 1000 control + 1000 perturbed cells from an Engreitz lab Perturb-seq screen) is not in the clone. The example scripts and notebook download it from the GitHub release on first run, or fetch it with `python scripts/get_test_data.py`.

## Input
DeltaNMF expects expression matrices in **genes × cells** orientation:

- `X_control` / `X_ntc`: shape `(n_genes, n_control_cells)`
- `X_case` / `X_spec`: shape `(n_genes, n_case_cells)` (two-stage only)
- `gene_names`: list/array of length `n_genes` matching the rows of `X_*`

If you start from an `.h5ad`, `deltanmf/io.py::h5ad_to_npy(...)` will:
- split cells by `adata.obs[condition_key]`
- extract `adata.X` or `adata.layers[layer]`
- convert to dense (if sparse)
- transpose to **genes × cells**

---
## Quickstart: One-Stage (Control-Only)
Edit `example_scripts/run_onestage.py` and set:
- `h5ad_path`
- `out`
- `ntc_key`, `condition_key`
- `USE_FM` and resource choice (`scgpt` vs `transcriptformer`)
- `K`

Then run:
```bash
python example_scripts/run_onestage.py
```

If you're calling the API directly, stage-1 NTC fitting can run in either mode:
- full-batch: `use_minibatch_ntc=False` (what `run_onestage.py` uses)
- minibatch over cells (API default): `use_minibatch_ntc=True` and `minibatch_size_ntc=40960` (or your preferred size)

## Quickstart: Two-Stage (Case-Control)
Edit `example_scripts/run_twostage.py` and set:
- `h5ad_path`
- `out`
- `ntc_key`, `condition_key`, and optionally `case_key`
- `USE_FM` and resource choice (`scgpt` vs `transcriptformer`). The script ships with `USE_FM = True`, which needs the [resources](#resources-scgpt-and-transcriptformer-gene-similarity) below; set it to `False` if you have not built them.
- k values

Then run:
```bash
python example_scripts/run_twostage.py
```

Two-stage has the same stage-1 option:
- full-batch baseline fitting: `stage1_use_minibatch_ntc=False`
- minibatch baseline fitting (API default): `stage1_use_minibatch_ntc=True` and `stage1_minibatch_size_ntc=40960`

Both example scripts write `.npy`, `.tsv` and `.csv` outputs to `resources/out/` by default. To list the top genes of each program:
```bash
python example_scripts/extract_top_program_genes.py resources/out --n-top 300   # writes resources/out/top_program_genes/
```
`example_scripts/example_notebook.ipynb` walks through the same steps interactively.

**Command-line alternative:** `scripts/run_deltanmf.py` runs either mode without editing a script, for example:
```bash
python scripts/run_deltanmf.py --mode twostage --h5ad data.h5ad --condition-key condition --ntc-key NTC \
    --k1 20 --k2 10 --out results/ [--fm scgpt|transcriptformer]
```
Run `python scripts/run_deltanmf.py --help` for all options.

**Running without foundation-model regularization** (`use_fm`):

Both `run_onestage_deltanmf` and `run_twostage_deltanmf` accept a `use_fm` flag. When `use_fm=False`, the FM Laplacian term is disabled entirely: `S_E` is never loaded, the gene set is not intersected with `S_E`'s gene list, and the solver runs plain (regularizer-free, aside from non-negativity) NMF / two-stage case-control NMF. Use this when you want a pure-data baseline, lack a precomputed `S_E`, or want to compare against the FM-regularized variant.

- One-stage: `run_onestage_deltanmf(..., use_fm=False)` — `S_E_PATH`/`S_E_GENES_PATH` may be omitted. If `use_fm` is not given, it is turned on only when `rel_alpha > 0`.
- Two-stage: `run_twostage_deltanmf(..., use_fm=False)` — `S_E_PATH`/`S_E_GENES_PATH` may be omitted; `stage1_rel_alpha`, `stage2_rel_alpha`, `stage2_rel_gamma` are ignored. The default is `use_fm=True`.

With `use_fm=True`, `S_E` is loaded, genes are intersected with `S_E`'s gene list, and FM regularization is applied according to the `rel_alpha`/`rel_gamma` parameters.

**Stage-2 memory mode** (`stage2_use_hybrid_memory`, default `False`):

By default, stage 2 uses the standard GPU solver (`solve_specific_with_fixed_ntc`), which loads the entire `X_spec` matrix into VRAM upfront. This is simple and fast but will OOM if `X_spec` is too large to fit alongside the model parameters.

For large case matrices, set `stage2_use_hybrid_memory=True` to use a memory-aware GPU solver (`solve_specific_with_fixed_ntc_hybrid_fast`) that adapts to available VRAM:
1. **Tier 1** — keeps `X_spec` on GPU (like the default solver) but auto-tunes the batch size based on remaining VRAM after model allocation
2. **Tier 2** — if VRAM is insufficient (< 40 % free or OOM), keeps `X_spec` on CPU and streams batches to GPU via pinned memory

The solver prints VRAM diagnostics at startup so you can see which tier was selected. Use this when your case matrix is large enough that the default solver OOMs.

---

## Resources: scGPT and TranscriptFormer Gene Similarity
*Applies to both parts: the skill's `--fm` option and the manual `USE_FM` / `use_fm` setting.*

DeltaNMF’s optional regularization uses a gene–gene similarity matrix `S_E`, aligned to your dataset’s genes via a companion gene-order JSON.

The runner scripts expect:
- `resources/<model>/S_E_relu.npy`
- `resources/<model>/genes_order.json`

### Generate scGPT and TranscriptFormer resources
You can generate scGPT or TranscriptFormer-derived files by running:
- `resources/transcriptformer/create_transformer_similarity_matrix_transcriptformer.py`
- `resources/scgpt/create_transformer_similarity_matrix_scgpt.py`

After generation, place outputs at:

- `resources/{}/S_E_relu.npy`
- `resources/{}/genes_order.json`

See `resources/README.md` for where to download the embeddings.


## Notes

- **Gene alignment matters:** `S_E` must correspond to the same gene naming convention as `gene_names` (the code aligns and filters genes; mismatches reduce coverage). Use ENSEMBL IDs
- **Memory:** `S_E` is dense and can be large. Use `float32` and store on disk; load only when needed.


## Citation

If you use this code, please cite:

Karpurapu, A., Gersbach, C. A., & Singh, R. (2026). **DeltaNMF: A Two-Stage Neural NMF for Differential Gene Program Discovery**. *bioRxiv*. https://doi.org/10.64898/2026.01.22.701049

```bibtex
@article{karpurapu2026deltanmf,
  title = {DeltaNMF: A Two-Stage Neural NMF for Differential Gene Program Discovery},
  author = {Karpurapu, Anish and Gersbach, Charles A. and Singh, Rohit},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.01.22.701049},
  url = {https://www.biorxiv.org/content/10.64898/2026.01.22.701049v1}
}
```

## License

CC BY NC SA 4.0

This work is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License. To view a copy of this license, visit http://creativecommons.org/licenses/by-nc-sa/4.0/ or send a letter to Creative Commons, PO Box 1866, Mountain View, CA 94042, USA.


## Contact
For questions and issues, please open a GitHub issue or contact the maintainers.
