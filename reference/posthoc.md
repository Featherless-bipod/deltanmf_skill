# Post-hoc analysis of DeltaNMF results

Read this after a run (SKILL.md step 6). Every script takes the results folder (`--results <outdir>/results`) and writes into `<outdir>/posthoc/...` or `<outdir>/figures` (layout in SKILL.md). If genes are Ensembl IDs, pass `--h5ad`, so they get mapped to symbols. Pass `--symbol-col` if the column is not found automatically.

Pick what fits the user's question. Before running, add each chosen analysis to the process map as its own step:
```bash
python scripts/pipeline_map.py set <outdir> enrich_go --label "GSEA/ORA vs GO" --note "case_* programs, top 300 genes"
```

## Contents
1. Pathway matching (GSEA / ORA)
2. Matching programs to perturbations (regulator identification)
3. Differential expression (genes or program usage)
4. Matching programs to a DE / disease signature
5. Plots
6. Interpretation pitfalls

## 1. Pathway matching: what biology is each program?

```bash
python scripts/enrich.py --results R --out <outdir>/posthoc/enrich [--library GO_Biological_Process_2023] \
    [--method gsea,ora] [--top-n 300] [--programs case_] [--h5ad D]
```
- **Reference sets.** GO Biological Process is the default. Use `KEGG_2021_Human` when a smaller, pathway-level reference is wanted (fewer, broader terms, faster); `MSigDB_Hallmark_2020` is smaller still. Comma-list several. Pass a `.gmt` path when offline, or for mouse (Enrichr libraries are human upper-case symbols).
- **GSEA (prerank)** ranks all genes by their loading in the program. Read `NES` (positive = enriched among the top-loaded genes) and `FDR q-val` (≤ 0.25 is the usual GSEA threshold; ≤ 0.05 is strict).
- **ORA** tests the top `--top-n` genes (300 by default) against all genes in W as background, using `Adjusted P-value`. It is more sensitive to the top-N cutoff. Report it alongside GSEA, not instead of it.
- Outputs: `<library>_{gsea,ora}.csv` (every term, with a `Program` column) and `*_top5.csv` (summary per program). Enrichr libraries need internet access.

## 2. Matching programs to perturbations (regulator identification): which target drives which program?

```bash
python scripts/program_stats.py --results R --h5ad D --groupby target --control control --out <outdir>/posthoc/stats \
    [--method mwu|limma] [--reference control|others] [--split-multi] [--min-cells 10] [--top-cells 50]
```
- For each group and program: mean usage, `diff` (group mean − reference mean), `log2fc`, `t` (limma only), a p-value, BH `fdr` across all group × program tests, and `fdr_within_group` (BH across programs within one group, the limma/CAD convention).
- A target whose knockdown significantly shifts a program is a candidate **regulator** of that program.
- **Groups.** `--groupby target` (from make_condition.py) groups cells per gene. `--groupby called_guides --split-multi` gives per-guide results. With `--split-multi`, a cell with `nt_g1,TTN_g1` also counts as control, so prefer `target` for clean controls.

**Reference.**
- `case_*` programs are always compared with the other non-control cells, because control cells were never fit on them (their usage is 0 by construction).
- `baseline_*` programs: `--reference control` (default) compares with control cells, which answers "does this knockdown change the program compared with unperturbed cells?". `--reference others` compares with the other perturbed cells, which answers "is this target special among all knockdowns?". It also cancels effects shared by every perturbation, such as a general response to CRISPR or to cutting.

**Which test** (`--method`):

| situation | use | why |
|---|---|---|
| default, exploratory, or usage is skewed or zero-heavy (many cells near 0 in a program) | `mwu` (Mann-Whitney) | rank-based, so a few extreme cells cannot drive the result; makes no assumption about the usage distribution |
| the user wants the size of the shift as a mean difference (`diff`, `t`), or wants to compare with a limma analysis or the DeltaNMF CAD paper | `limma` | a linear model on the mean difference, the standard in Perturb-seq regulator screens |
| many small groups (about 20–50 cells each) | `limma` | eBayes shrinks each program's variance toward the average across programs, which stabilizes small-group tests |
| reproduce the CAD regulator analysis | `--method limma --reference others --min-cells 20`, read `fdr_within_group` | the original R script's design: one target vs all other targets, BH within each target |
| covariates (batch, depth) or a permutation test are needed | `de.py --results` (section 3) | program_stats has no covariates |

- If `mwu` and `limma` disagree on a hit, check whether a few extreme cells drive the mean (limma hit, no mwu hit) or a broad, small shift drives the ranks (mwu hit, no limma hit). Report both.
- Report `fdr` by default. `fdr_within_group` is less strict (it ignores the number of targets), so name it when you use it.
- Neither test models donor or batch: each cell counts as independent, so with many cells, p-values are very small. Rank hits by effect size (`diff`, `log2fc`) as well as by FDR.

**Outputs:**
- `usage_stats.csv`: long table.
- `usage_log2fc.csv`: groups × programs, ready for a heatmap.
- `top_groups_per_program.csv`: up to 3 up-used groups per program at FDR ≤ 0.05 (the top regulators).
- `top_cells_groups.csv`: the groups of each program's top-usage cells (the counting approach from the old notebook).

## 3. Differential expression

```bash
python scripts/de.py --h5ad D --groupby target --reference control --method <m> --out <outdir>/posthoc/de \
    [--layer counts] [--groups TTN,FLNC] [--covariates total_counts,pct_counts_mt,batch] [--n-perm 2000]
# the same tests on program usage instead of genes
python scripts/de.py --results R --h5ad D --groupby target --reference control --method ols --out <outdir>/posthoc/de_usage
```
Genes are normalized to 10k counts per cell and log1p-transformed first. Pass `--log-normalized` if the matrix already is.

| method | model | use when | cost |
|---|---|---|---|
| `wilcoxon` (default) | rank-sum, per gene | quick first pass with no covariates | fast |
| `t-test` | Welch t, per gene | quick, large groups | fast |
| `ols` | multivariable linear regression `expr ~ group + covariates`, t-test on the group coefficient | depth, %mito or batch could confound the comparison | fast (vectorized) |
| `lr` | logistic regression, likelihood-ratio test `group ~ expr + covariates` vs `group ~ covariates` | a covariate-adjusted test that makes no distribution assumption on expression (Seurat "LR") | slow: one fit per gene, so restrict with `--groups` and `--min-pct` |
| `perm` | permutation Welch t-test (`--n-perm` label shuffles) | small groups, or doubts about parametric assumptions | medium; the p-value floor is 1/(n_perm+1), so raise `--n-perm` to get small FDRs across many genes |
| `logreg` | scanpy multivariable logistic classifier | ranking marker genes | gives scores only, no p-values |

- Covariates: numeric columns are z-scored, categorical columns are one-hot encoded. They apply to `ols` and `lr` only.
- Outputs: `de_<group>.csv` (index = gene or program; `log2FoldChange` from group means; `effect` = model coefficient; `pvalue`; `padj` (BH); `pct_group`/`pct_ref` detection rates) and `de_all.csv`.
- `--results` mode drops `case_*` programs when `--reference` is a control label, since control usage for them is 0 by construction. Use `--reference rest` or program_stats.py for those.

## 4. Matching programs to a DE / disease signature

```bash
python scripts/enrich.py --results R --out <outdir>/posthoc/enrich_de --de-csv <de.csv> [--lfc-col log2FoldChange --padj-col padj --padj 0.05]
```
This turns the DE table (from de.py, or external bulk/patient DE) into `DE_up`, `DE_down` and `DE_sig` gene sets, then runs GSEA and ORA of each program against them. It answers "does program X look like the disease / perturbation signature?". External tables only need a gene index plus fold-change and adjusted-p columns.

## 5. Plots

```bash
python scripts/plots.py embed   --results R --h5ad D --color condition,target --method umap,tsne,pca [--on usage|expr] --out <outdir>/figures
python scripts/plots.py heatmap --results R --h5ad D --groupby target [--min-cells 10] --out <outdir>/figures
python scripts/plots.py overlap --results R [--top-n 50] --out <outdir>/figures
python scripts/plots.py volcano --results R --de-csv <de.csv> --program case_0 [--top-n 50] --out <outdir>/figures
```
| plot | file | shows |
|---|---|---|
| embed | `{umap,tsne,pca}_{usage,expr}.png` | cells colored by obs columns and the 8 most variable programs. `--on usage` embeds program usage; `--on expr` uses the standard HVG→PCA pipeline |
| heatmap | `usage_heatmap_<groupby>.png` | mean usage per group × program, z-scored per program, clustered |
| overlap | `top<N>_jaccard.{png,csv}` | Jaccard overlap of the programs' top genes; high off-diagonal values mean redundant programs (K may be too high) |
| volcano | `volcano_<program>.png` | a DE table with one program's top genes highlighted |

## 6. Interpretation pitfalls

- In two-stage results, control cells have `case_*` usage = 0 by construction. So in `embed --on usage`, controls partly separate for that reason alone. Use `--on expr` to show real expression structure.
- Usage scales are only comparable within a stage. A shifted `baseline_*` mean between `H_stage1` and `H_stage2` is the intended "shared program used more or less in cases" signal. Treat it as relative, not absolute.
- Many groups × programs means many tests. Report FDR, not raw p-values.
- If two programs share most of their top genes (overlap plot) and the same pathways, say so. They may be one program split in two.
