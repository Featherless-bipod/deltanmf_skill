#!/usr/bin/env python3
"""
Deterministic Interactive HTML Explorer Generator for DeltaNMF Outputs (SKILL.md step 7).

Usage:
  python scripts/report.py --deltanmf-outdir <outdir>            # writes <outdir>/report.html
  python scripts/report.py --deltanmf-outdir <outdir> --annotations resources/annotations/cad_programs.json -o x.html
Every input it understands is listed in INPUT_CATALOG below and on the report's Summary tab ("Data Inputs").

Builds a 100% self-contained, offline-capable single-file HTML explorer with:
  - Overview tab (KPI summary, advisories, pleiotropic regulators, program similarity, directory)
  - Program Explorer (master-detail split view: genes, cell types/states, regulators, ORA/GSEA/DE)
  - Gene Explorer (gene search, program prevalence, specificity tau, original DE, cell-state expr, partners)
  - Apple Human Interface Guidelines (accessibility contrast, semantic dark/light tokens, typography, keyboard nav)

Gracefully omits any panel or tab whose backing data is not supplied.
"""

import argparse
import base64
import datetime as dt
import html
import json
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.stats import false_discovery_control
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


# ---------------------------------------------------------------------------
# Library labels
# ---------------------------------------------------------------------------
LIB_SHORT_MAP = {
    "GO_Biological_Process": "GO BP",
    "GO_Biological_Process_2023": "GO BP 2023",
    "GO_Molecular_Function": "GO MF",
    "GO_Cellular_Component": "GO CC",
    "Reactome_2022": "Reactome",
    "KEGG_2021_Human": "KEGG",
    "WikiPathways_2024_Human": "WikiP",
}

S_PHASE_GENES = [
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2",
    "MCM6", "CDCA7", "DTL", "PRIM1", "UHRF1", "HELLS", "RFC2", "RPA2", "NASP",
    "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7", "POLD3", "MSH2",
    "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM",
    "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8",
]

G2M_PHASE_GENES = [
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80",
    "CKS2", "NUF2", "CKS1B", "MKI67", "TMPO", "CENPF", "TACC3", "SMC4", "CCNB2",
    "CKAP2L", "CKAP2", "AURKB", "BUB1", "KIF11", "ANP32E", "TUBB4B", "GTSE1",
    "KIF20B", "HJURP", "CDCA3", "CDC20", "TTK", "CDC25C", "KIF2C", "RANGAP1",
    "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR", "AURKA",
    "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3",
    "CBX5", "CENPA",
]

CELL_STATE_PANELS = {
    "Contractile CM": ["RYR2", "MYH7", "TNNT2", "ACTN2", "TTN", "CACNA1C", "ACTC1", "CSRP3"],
    "Atrial / Early CM": ["MYL7", "MYL4", "TNNI1", "NPPA", "NPPB"],
    "Conduction / Excitable": ["ERBB4", "KCNQ5", "SCN5A", "FGF12", "ANK2"],
    "Fibroblast / ECM": ["COL1A1", "COL3A1", "POSTN", "DCN", "MMP2", "LUM", "FN1"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "KDR", "CLDN5"],
    "Smooth Muscle / Mural": ["ACTA2", "TAGLN", "MYH11", "PDGFRB"],
    "Immune / Myeloid": ["PTPRC", "TYROBP", "CSF1R", "AIF1", "CD74", "C1QA"],
    "Mitotic / Cycling": ["MKI67", "TOP2A", "CENPF", "TPX2", "CDK1", "PCNA"],
    "Stress / ISR": ["GDF15", "DDIT3", "ATF4", "CDKN1A", "SQSTM1", "HSPA5"],
    "Metabolic / OXPHOS": ["COX7C", "COX5B", "ATP5F1E", "NDUFA4"],
}

# Every input the explorer understands: (key, label, where it comes from, what it powers).
# Shown on the Summary page so readers see what fed this report and what could be added.
INPUT_CATALOG = [
    ("w", "Gene loadings (W)", "results/W_combined.csv or W.csv (run_deltanmf.py) · --w-matrix",
     "Program gene lists, Genes tab, program similarity"),
    ("h", "Cell usage (H)", "results/H.csv or H_stage1 + H_stage2 (run_deltanmf.py) · --h-matrix",
     "Cell-identity enrichment, atlas usage coloring, QC correlates"),
    ("h5ad", "Single-cell expression (.h5ad)", "<outdir>/data/*.h5ad (make_condition.py) · --h5ad",
     "Gene symbols, cell states, atlas, original-data DE"),
    ("meta", "Cell metadata", "--meta (CSV/TSV, needs a target column)",
     "Perturbation labels when no .h5ad; limma regulators computed from H"),
    ("summary", "Analysis summary", "<outdir>/SUMMARY.md (SKILL.md step 7)",
     "Analysis Summary card: decisions, programs, hits, caveats"),
    ("diagnostics", "Run diagnostics", "results/run_config.json, pipeline.json (pipeline_map.py), kselect/*.json (select_k.py)",
     "Run summary, pipeline steps, K-selection chart"),
    ("reg_primary", "Regulator statistics",
     "posthoc/stats*/usage_stats.csv (program_stats.py, --method mwu|limma) or posthoc/*/de_all.csv on programs (de.py --results) · --limma",
     "Top Regulators, regulator map, pleiotropic regulators"),
    ("reg_secondary", "Second regulator test", "a second program_stats.py or de.py --results run, e.g. posthoc/stats_limma/",
     "Alternate test toggle in Top Regulators"),
    ("ora", "Pathway ORA", "posthoc/enrich/*_ora.csv (enrich.py) · --ora",
     "Pathway tables, program annotations, biological themes"),
    ("gsea", "Pathway GSEA", "posthoc/enrich/*_gsea.csv (enrich.py)",
     "GSEA tab with NES and leading-edge genes"),
    ("disease", "Disease signature enrichment", "posthoc/enrich_de/*.csv (enrich.py --de-csv)",
     "Disease tab and disease overlap"),
    ("gene_de_tables", "Gene differential expression", "posthoc/de*/de_all.csv on genes (de.py)",
     "Gene DE card: significant genes up/down per group"),
    ("figures", "Figures", "<outdir>/figures/*.png (plots.py)",
     "Figures gallery: embeddings, usage heatmap, program overlap, volcano"),
    ("cnmf", "cNMF comparison", "posthoc/compare_cnmf/best_match.csv",
     "Reproducibility match per program"),
    ("gene_de", "External gene DE", "--gene-de (CSV/TSV with gene, log2FoldChange, padj)",
     "Gene-level DE in the Genes tab when no .h5ad is given"),
    ("model_dir", "Legacy model workbook", "--model-dir (top_genes_and_regulators_per_program_fixed.xlsx)",
     "Top genes, H-weight regulators, ORA from older runs"),
    ("annotations", "Curated program names", "--annotations (JSON: program -> description), e.g. resources/annotations/cad_programs.json",
     "Custom program descriptions (top ORA term otherwise)"),
]


def _describe_source(path: Any, df: Optional[pd.DataFrame] = None, note: str = "") -> Dict[str, str]:
    """One loaded input for the Summary page: file name(s) plus a short size note."""
    paths = path if isinstance(path, (list, tuple)) else [path]
    names = [Path(x).name for x in paths if x is not None]
    shown = ", ".join(names[:3]) + (f" +{len(names) - 3} more" if len(names) > 3 else "")
    size = f"{df.shape[0]:,} × {df.shape[1]:,}" if df is not None and not df.empty else ""
    return {"source": shown, "detail": " · ".join(x for x in (size, note) if x)}


# ---------------------------------------------------------------------------
# Lightweight built-in .xlsx reader (no openpyxl dependency)
# ---------------------------------------------------------------------------
def _col_letters_to_idx(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def list_xlsx_sheets(xlsx_path: Path) -> List[str]:
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        return [sh.attrib.get("name", "") for sh in wb_root.findall(f".//{{{ns_main}}}sheet")]


def read_xlsx_sheet(xlsx_path: Path, sheet_name: str) -> pd.DataFrame:
    """Read a single sheet from an .xlsx file using stdlib zipfile + ElementTree."""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{{{ns_main}}}si"):
                parts = [t.text or "" for t in si.iter(f"{{{ns_main}}}t")]
                shared_strings.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        target_path: Optional[str] = None
        available_sheets: List[str] = []
        for sh in wb_root.findall(f".//{{{ns_main}}}sheet"):
            name = sh.attrib.get("name", "")
            available_sheets.append(name)
            if name == sheet_name:
                rid = sh.attrib.get(f"{{{ns_rel}}}id")
                raw_target = rid_to_target[rid].lstrip("/")
                if not raw_target.startswith("xl/"):
                    raw_target = f"xl/{raw_target}"
                target_path = raw_target

        if target_path is None:
            raise ValueError(f"Sheet '{sheet_name}' not found in {xlsx_path}. Available: {available_sheets}")

        ws_root = ET.fromstring(zf.read(target_path))
        rows_data: List[List[Optional[str]]] = []
        max_cols = 0

        for row_el in ws_root.findall(f".//{{{ns_main}}}row"):
            row_dict: Dict[int, Optional[str]] = {}
            for c_el in row_el.findall(f"{{{ns_main}}}c"):
                ref = c_el.attrib.get("r", "")
                col_idx = _col_letters_to_idx(ref) if ref else len(row_dict)
                c_type = c_el.attrib.get("t", "")
                v_el = c_el.find(f"{{{ns_main}}}v")
                is_el = c_el.find(f"{{{ns_main}}}is")

                val: Optional[str] = None
                if c_type == "s" and v_el is not None and v_el.text is not None:
                    val = shared_strings[int(v_el.text)]
                elif c_type == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.iter(f"{{{ns_main}}}t"))
                elif v_el is not None:
                    val = v_el.text

                row_dict[col_idx] = val
                if col_idx + 1 > max_cols:
                    max_cols = col_idx + 1

            if row_dict:
                rows_data.append([row_dict.get(i) for i in range(max_cols)])

        if not rows_data:
            return pd.DataFrame()

        header = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(rows_data[0])]
        body = [(r + [None] * (len(header) - len(r)))[:len(header)] for r in rows_data[1:]]
        df = pd.DataFrame(body, columns=header)
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
        return df


def read_table(path: Path, sheet: Optional[str] = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        if sheet is None:
            sheet = list_xlsx_sheets(path)[0]
        return read_xlsx_sheet(path, sheet)
    sep = "\t" if suffix in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=sep)


def load_limma_from_cad_workbook(xlsx_path: Path) -> pd.DataFrame:
    sheets = [s for s in list_xlsx_sheets(xlsx_path) if s != "_summary"]
    frames = []
    for sh in sheets:
        df = read_xlsx_sheet(xlsx_path, sh)
        if "program" not in df.columns:
            df["program"] = sh
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# General helpers & JSON sanitization
# ---------------------------------------------------------------------------
def xlsx_to_limma_name(prog_name: str) -> str:
    m = re.match(r"^(NTC|Specific)_(\d+)$", str(prog_name))
    if not m:
        return str(prog_name)
    prefix, idx = m.group(1), int(m.group(2)) - 1
    return f"baseline_{idx}" if prefix == "NTC" else f"case_{idx}"


def shorten_ora_term(term: Any) -> str:
    if term is None or (isinstance(term, float) and math.isnan(term)):
        return ""
    t = re.sub(r"\s*\(GO:\d+\)\s*$", "", str(term))
    t = re.sub(r"\s*R-HSA-\d+\s*$", "", t)
    t = re.sub(r"\s*WP\d+\s*$", "", t)
    return t.strip()


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf and numpy scalars for strict JSON output."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return str(obj)


def _program_stage(prog_name: str) -> str:
    s = str(prog_name).lower()
    if s.startswith("baseline_") or s.startswith("ntc_"):
        return "baseline"
    if s.startswith("case_") or s.startswith("specific_"):
        return "case"
    return "program"


def _clean_float(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, digits)


def _clean_p(val: Any) -> Optional[float]:
    """P-values keep 3 significant figures; fixed-decimal rounding turned 1e-60 into 0."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return float(f"{v:.3g}") if math.isfinite(v) else None


def _clean_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return int(round(v))


# ---------------------------------------------------------------------------
# W / H / h5ad loading & mapping
# ---------------------------------------------------------------------------
def choose_best_h5ad(h5ad_candidates: List[Path], h_index: Optional[pd.Index]) -> Optional[Path]:
    """Select the .h5ad file whose cell IDs overlap most with H (or largest n_obs)."""
    if not h5ad_candidates:
        return None
    if len(h5ad_candidates) == 1:
        return h5ad_candidates[0]
    import anndata as ad

    best_path = h5ad_candidates[0]
    best_score = (-1, -1)
    for cand in h5ad_candidates:
        try:
            a = ad.read_h5ad(cand, backed="r")
            overlap = int(h_index.isin(a.obs_names).sum()) if h_index is not None else 0
            score = (overlap, int(a.n_obs))
            if score > best_score:
                best_score = score
                best_path = cand
        except Exception:
            continue
    return best_path


def map_ensembl_to_symbols(w_df: pd.DataFrame, h5ad_path: Optional[Path]) -> pd.DataFrame:
    """Map Ensembl IDs in W index to gene symbols via an .h5ad file's var table."""
    if h5ad_path is None or not h5ad_path.exists():
        return w_df
    if w_df.index.astype(str).str.startswith("ENS").mean() <= 0.5:
        return w_df
    try:
        import anndata as ad
        var = ad.read_h5ad(h5ad_path, backed="r").var
    except Exception:
        return w_df

    if "gene_ids" in var.columns and var["gene_ids"].astype(str).str.startswith("ENS").mean() > 0.5:
        ens_to_sym = pd.Series(var.index.astype(str), index=var["gene_ids"].astype(str))
        sym = ens_to_sym.reindex(w_df.index.astype(str))
    else:
        sym_cols = ("gene_name", "gene_symbol", "gene_symbols", "feature_name", "symbol", "gene")
        col = next((c for c in sym_cols if c in var.columns), None)
        if col is None:
            return w_df
        sym = var[col].astype(str).reindex(w_df.index.astype(str))

    keep = sym.notna().values
    w_mapped = w_df.iloc[keep].copy()
    w_mapped.index = sym.iloc[keep].values
    return w_mapped.groupby(level=0).max()


def load_h_matrix(h_path: Optional[Path], results_dir: Optional[Path]) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Load H matrix (cells x programs). Handles single H.csv or two-stage
    H_stage1.csv + H_stage2.csv, and checks for stage1->stage2 baseline scale shift.
    """
    advisory: Optional[str] = None
    if h_path is not None and h_path.exists():
        sep = "\t" if h_path.suffix.lower() in {".tsv", ".txt"} else ","
        h_df = pd.read_csv(h_path, sep=sep, index_col=0)
        return h_df, None

    if results_dir is None or not results_dir.exists():
        return pd.DataFrame(), None

    single_h = results_dir / "H.csv"
    h1_path = results_dir / "H_stage1.csv"
    h2_path = results_dir / "H_stage2.csv"

    if single_h.exists():
        return pd.read_csv(single_h, index_col=0), None

    if h1_path.exists() and h2_path.exists():
        h1 = pd.read_csv(h1_path, index_col=0)
        h2 = pd.read_csv(h2_path, index_col=0)
        shared_base = [c for c in h1.columns if c in h2.columns]
        if shared_base:
            s1_sum = float(h1[shared_base].sum(axis=1).mean())
            s2_sum = float(h2[shared_base].sum(axis=1).mean())
            if s1_sum > 0 and s2_sum < 0.35 * s1_sum:
                advisory = (
                    f"In this two-stage run, perturbed cells shift most usage onto case_* programs "
                    f"(mean baseline sum drops from {s1_sum:.2f} in stage-1 controls to {s2_sum:.2f} in stage-2 cases). "
                    f"Control-vs-perturbed tests on baseline_* programs reflect that stage scale shift; "
                    f"prefer within-perturbed comparisons when available."
                )
        combined = pd.concat([h1, h2]).fillna(0.0)[h2.columns]
        return combined, advisory

    if h2_path.exists():
        return pd.read_csv(h2_path, index_col=0), None
    if h1_path.exists():
        return pd.read_csv(h1_path, index_col=0), None

    return pd.DataFrame(), None


def compute_limma_like_from_h(h_df: pd.DataFrame, meta_df: pd.DataFrame, ntc_label: str = "NTC",
                              target_col: str = "target") -> pd.DataFrame:
    """limma moderated t per (program, target) vs control cells, via program_stats.py (same test as the skill)."""
    from program_stats import stats as usage_stats

    common = h_df.index.intersection(meta_df.index)
    if len(common) == 0:
        raise ValueError("No overlapping cell IDs between H matrix and metadata.")
    if target_col not in meta_df.columns:
        raise ValueError(f"Metadata missing required column '{target_col}'.")
    labels = meta_df.loc[common, target_col].astype(str)
    if not (labels == str(ntc_label)).any():
        raise ValueError(f"No control cells found with {target_col} == '{ntc_label}'.")
    return usage_stats(h_df.loc[common], labels, str(ntc_label), 2, method="limma", reference="control")


def regulator_label(path: Path, df: pd.DataFrame) -> str:
    """Human label for a regulator table from the params.json that program_stats.py / de.py write next to it."""
    pj = path.parent / "params.json"
    prm = json.loads(pj.read_text()) if pj.exists() else {}
    if path.name == "usage_stats.csv":
        method = prm.get("method") or ("limma" if "t" in df and df["t"].notna().any() else "mwu")
        ref = "vs other perturbed cells" if prm.get("reference") == "others" else "baseline vs control"
        return f"{'limma moderated t' if method == 'limma' else 'Mann-Whitney'} ({ref}) · {path.parent.name}"
    cov = f" + {prm['covariates']}" if prm.get("covariates") else ""
    return f"{prm.get('method', 'de.py')}{cov} vs {prm.get('reference', 'rest')} · {path.parent.name}"


def gene_de_summary(path: Path, padj_thresh: float, n_top: int = 8) -> List[List[Any]]:
    """[group, n_up, n_down, top_up, top_down] per group of a de.py gene table."""
    # shortcut: reads the whole long table; for thousands of groups x 20k genes, read in chunks instead
    df = pd.read_csv(path, usecols=["group", "feature", "log2FoldChange", "padj"])
    rows = []
    for g, d in df[df["padj"] <= padj_thresh].groupby("group"):
        up, dn = d[d.log2FoldChange > 0], d[d.log2FoldChange < 0]
        rows.append([str(g), len(up), len(dn),
                     up.nlargest(n_top, "log2FoldChange")["feature"].astype(str).tolist(),
                     dn.nsmallest(n_top, "log2FoldChange")["feature"].astype(str).tolist()])
    return sorted(rows, key=lambda r: -(r[1] + r[2]))[:300]


def normalize_regulator_df(df: pd.DataFrame, target_counts: Optional[Dict[str, int]] = None) -> pd.DataFrame:
    """Standardize regulator test DataFrame columns to program, target, logFC, p_value, padj, n_cells, n_guides, t."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "diff" in out.columns and "t" in out.columns and out["t"].notna().any():
        out["logFC"] = out["diff"]  # limma: additive usage difference, as in the R script's logFC
    rename_map = {
        "group": "target",
        "feature": "program",
        "log2fc": "logFC",
        "log2FoldChange": "logFC",
        "pvalue": "p_value",
        "fdr": "padj",
    }
    for k, v in rename_map.items():
        if k in out.columns and v not in out.columns:
            out = out.rename(columns={k: v})
    for col in ["logFC", "p_value", "padj", "t", "n_cells", "n_guides"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "n_cells" not in out.columns:
        if target_counts:
            out["n_cells"] = out["target"].astype(str).map(target_counts)
        else:
            out["n_cells"] = np.nan
    if "n_guides" not in out.columns:
        out["n_guides"] = np.nan
    if "t" not in out.columns:
        out["t"] = np.nan
    return out


# ---------------------------------------------------------------------------
# Single-Cell Expression Normalization, Cell States/Cycle, & Vectorized DE
# ---------------------------------------------------------------------------
def _score_gene_set_vs_bg(
    X_log: sparse.csr_matrix,
    gene_mean: np.ndarray,
    var_names: pd.Index,
    gene_list: Sequence[str],
    seed: int = 42,
) -> np.ndarray:
    """Fast expression-binned cell score (Tirosh/Scanpy style) without mutating AnnData."""
    present = [g for g in gene_list if g in var_names]
    if not present:
        return np.zeros(X_log.shape[0], dtype=np.float32)
    idx = np.array([var_names.get_loc(g) for g in present], dtype=int)
    fg_mean = np.asarray(X_log[:, idx].mean(axis=1)).ravel()

    # Sample expression-matched background genes across 25 bins
    rng = np.random.default_rng(seed)
    n_bins = min(25, max(2, len(gene_mean) // 50))
    bins = pd.qcut(gene_mean, q=n_bins, labels=False, duplicates="drop")
    bg_indices: List[int] = []
    fg_set = set(idx.tolist())
    for g_idx in idx:
        b = bins[g_idx]
        pool = np.where((bins == b) & (~np.isin(np.arange(len(gene_mean)), list(fg_set))))[0]
        if len(pool) > 0:
            chosen = rng.choice(pool, size=min(30, len(pool)), replace=False)
            bg_indices.extend(chosen.tolist())
    if not bg_indices:
        return fg_mean.astype(np.float32)
    bg_arr = np.array(sorted(set(bg_indices)), dtype=int)
    bg_mean = np.asarray(X_log[:, bg_arr].mean(axis=1)).ravel()
    return (fg_mean - bg_mean).astype(np.float32)


def prepare_expression_and_states(
    h5ad_path: Optional[Path],
    h_df: pd.DataFrame,
    meta_df: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """
    Load .h5ad (if provided), align with H/meta, normalize CP10K+log1p in memory,
    infer Cell Cycle Phases + unsupervised Transcriptional Cell States (with marker labels),
    and prepare sparse matrices for fast vectorized DE.
    """
    ctx: Dict[str, Any] = {
        "obs": pd.DataFrame(),
        "X_norm": None,
        "X_log": None,
        "X_sq": None,
        "X_pos": None,
        "var_names": pd.Index([]),
        "has_expr": False,
        "state_order": [],
        "phase_order": [],
        "xy_primary": None,
        "xy_pca": None,
        "embed_primary_name": "PCA",
        "embed_cell_ids": None,
    }

    if h5ad_path is not None and h5ad_path.exists():
        import anndata as ad
        from sklearn.cluster import KMeans
        from sklearn.decomposition import TruncatedSVD

        adata = ad.read_h5ad(h5ad_path)
        adata.var_names_make_unique()
        obs = adata.obs.copy()

        X_raw = adata.X
        if sparse.issparse(X_raw):
            X_csr = X_raw.tocsr().astype(np.float32)
        else:
            X_csr = sparse.csr_matrix(np.asarray(X_raw, dtype=np.float32))

        libsize = np.asarray(X_csr.sum(axis=1)).ravel()
        # Check if data is already log-normalized (small max & non-integers) vs raw counts
        sample_vals = X_csr.data[:min(5000, len(X_csr.data))]
        is_counts = len(sample_vals) == 0 or np.allclose(sample_vals, np.round(sample_vals))
        if is_counts or float(libsize.max()) > 100.0:
            scale = 1e4 / np.maximum(libsize, 1.0)
            X_norm = sparse.diags(scale.astype(np.float32)) @ X_csr
            X_log = X_norm.copy()
            X_log.data = np.log1p(X_log.data)
        else:
            X_log = X_csr
            X_norm = X_csr.copy()
            X_norm.data = np.expm1(X_norm.data)

        X_sq = X_log.copy()
        X_sq.data = X_sq.data ** 2
        X_pos = X_log.copy()
        X_pos.data = (X_pos.data > 0).astype(np.float32)

        gene_mean = np.asarray(X_log.mean(axis=0)).ravel()
        gene_sq_mean = np.asarray(X_sq.mean(axis=0)).ravel()
        gene_var = np.maximum(gene_sq_mean - gene_mean ** 2, 0.0)

        # 1. Cell Cycle Phases
        s_score = _score_gene_set_vs_bg(X_log, gene_mean, adata.var_names, S_PHASE_GENES, seed=42)
        g2m_score = _score_gene_set_vs_bg(X_log, gene_mean, adata.var_names, G2M_PHASE_GENES, seed=43)
        obs["S_score"] = s_score
        obs["G2M_score"] = g2m_score
        phase = np.where((s_score > 0) | (g2m_score > 0), np.where(s_score > g2m_score, "S", "G2M"), "G1")
        obs["Cell Cycle Phase"] = pd.Categorical(phase, categories=["G1", "S", "G2M"])
        ctx["phase_order"] = [ph for ph in ["G1", "S", "G2M"] if (obs["Cell Cycle Phase"] == ph).any()]

        # 2. Unsupervised Transcriptional Cell States (HVG -> SVD -> KMeans -> Marker/Panel Labeling)
        n_cells = adata.n_obs
        if n_cells >= 25 and adata.n_vars >= 20:
            n_hvg = min(2000, adata.n_vars)
            # Dispersion-based HVG selection on log1p matrix
            mean_nz = np.maximum(gene_mean, 1e-4)
            disp = gene_var / mean_nz
            hvg_idx = np.argsort(disp)[::-1][:n_hvg]
            X_hvg = X_log[:, hvg_idx]
            n_comp = min(20, n_cells - 1, n_hvg - 1)
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            pcs = svd.fit_transform(X_hvg)
            k_clust = min(6, max(3, int(round(np.sqrt(n_cells / 80.0)))))
            km = KMeans(n_clusters=k_clust, random_state=42, n_init=10)
            cl_ids = km.fit_predict(pcs)

            X_hvg_arr = X_hvg.toarray() if sparse.issparse(X_hvg) else np.asarray(X_hvg)
            hvg_names = np.array(adata.var_names[hvg_idx].astype(str))
            g_mu = X_hvg_arr.mean(axis=0)
            g_sd = X_hvg_arr.std(axis=0) + 1e-6

            # Precompute panel Z-scores per cell for archetype naming
            panel_cell_z: Dict[str, np.ndarray] = {}
            for pname, pgenes in CELL_STATE_PANELS.items():
                pres = [g for g in pgenes if g in adata.var_names]
                if len(pres) >= 2:
                    pidx = [adata.var_names.get_loc(g) for g in pres]
                    sc_vec = np.asarray(X_log[:, pidx].mean(axis=1)).ravel()
                    sd = float(sc_vec.std())
                    if sd > 1e-6:
                        panel_cell_z[pname] = (sc_vec - sc_vec.mean()) / sd

            is_symbol = np.array([not bool(re.match(r"^ENSG\d+$", nm)) for nm in hvg_names])
            cl_labels: Dict[int, str] = {}
            for c in range(k_clust):
                mask = cl_ids == c
                z = (X_hvg_arr[mask].mean(axis=0) - g_mu) / g_sd
                order = np.argsort(z)[::-1]
                sym_order = [i for i in order if is_symbol[i]]
                chosen_idx = sym_order[:2] if len(sym_order) >= 2 else order[:2].tolist()
                markers = ", ".join(hvg_names[chosen_idx].tolist())

                best_arch = None
                best_arch_z = 0.65
                for pname, zvec in panel_cell_z.items():
                    pz = float(zvec[mask].mean())
                    if pz > best_arch_z:
                        best_arch_z = pz
                        best_arch = pname

                if best_arch:
                    cl_labels[c] = f"C{c} \u00b7 {best_arch} ({markers})"
                else:
                    cl_labels[c] = f"C{c} ({markers})"

            ordered_labels = [cl_labels[c] for c in range(k_clust)]
            obs["Transcriptional Cell State"] = pd.Categorical(
                [cl_labels[c] for c in cl_ids], categories=ordered_labels
            )
            ctx["state_order"] = ordered_labels

            # 3. 2D Single-cell embeddings (PCA + t-SNE / UMAP)
            xy_pca = pcs[:, :2].astype(np.float32) if pcs.shape[1] >= 2 else None
            xy_primary = None
            primary_name = "PCA"
            if "X_umap" in adata.obsm and adata.obsm["X_umap"].shape[1] >= 2:
                xy_primary = np.asarray(adata.obsm["X_umap"][:, :2], dtype=np.float32)
                primary_name = "UMAP"
            elif "X_tsne" in adata.obsm and adata.obsm["X_tsne"].shape[1] >= 2:
                xy_primary = np.asarray(adata.obsm["X_tsne"][:, :2], dtype=np.float32)
                primary_name = "t-SNE"
            elif n_cells <= 8000 and pcs.shape[1] >= 2:
                from sklearn.manifold import TSNE
                perp = min(30, max(5, (n_cells - 1) // 4))
                tsne = TSNE(
                    n_components=2, perplexity=perp, init="pca",
                    learning_rate="auto", random_state=42, max_iter=500,
                )
                xy_primary = tsne.fit_transform(pcs).astype(np.float32)
                primary_name = "t-SNE"
            elif xy_pca is not None:
                xy_primary = xy_pca
                primary_name = "PCA"

            ctx["xy_primary"] = xy_primary
            ctx["xy_pca"] = xy_pca
            ctx["embed_primary_name"] = primary_name
            ctx["embed_cell_ids"] = obs.index

        ctx["obs"] = obs
        ctx["X_norm"] = X_norm
        ctx["X_log"] = X_log
        ctx["X_sq"] = X_sq
        ctx["X_pos"] = X_pos
        ctx["var_names"] = adata.var_names
        ctx["has_expr"] = True
    elif meta_df is not None and not meta_df.empty:
        ctx["obs"] = meta_df.copy()

    return ctx


def compute_cell_identities(
    programs: List[str],
    h_df: pd.DataFrame,
    obs: pd.DataFrame,
) -> Tuple[Dict[str, Dict[str, Any]], List[str], Dict[str, List[List[Any]]], Dict[str, Optional[str]]]:
    """
    Compute per-program cell identity enrichment & continuous QC correlations across all
    meaningful categorical columns in `obs`.
    """
    if h_df.empty or obs.empty:
        return {}, [], {}, {p: None for p in programs}

    common_cells = h_df.index.intersection(obs.index)
    if len(common_cells) == 0:
        h_df = h_df.T
        common_cells = h_df.index.intersection(obs.index)
    if len(common_cells) == 0:
        return {}, [], {}, {p: None for p in programs}

    h_al = h_df.loc[common_cells].copy()
    obs_al = obs.loc[common_cells].copy()

    # Derive Guide Multiplicity if available
    if "n_guides_ge_0.9" in obs_al.columns and "Guide Multiplicity" not in obs_al.columns:
        ng = pd.to_numeric(obs_al["n_guides_ge_0.9"], errors="coerce")
        cond_s = obs_al["condition"].astype(str) if "condition" in obs_al.columns else pd.Series("", index=obs_al.index)
        mult_labels = np.where(
            cond_s.str.lower().isin(["control", "ntc"]),
            "Control",
            np.where(ng <= 1, "Single Guide (MOI=1)", "Multi-Guide (MOI\u22652)"),
        )
        obs_al["Guide Multiplicity"] = pd.Categorical(
            mult_labels, categories=["Control", "Single Guide (MOI=1)", "Multi-Guide (MOI\u22652)"]
        )

    # Identify categorical dimensions to include (ordered thoughtfully)
    dim_candidates: List[Tuple[str, str]] = []
    preferred = [
        ("Transcriptional Cell State", "Transcriptional Cell State"),
        ("cell_type", "Cell Type"),
        ("celltype", "Cell Type"),
        ("Cell Type", "Cell Type"),
        ("Cell Cycle Phase", "Cell Cycle Phase"),
        ("condition", "Condition"),
        ("target", "Perturbation Target"),
        ("Guide Multiplicity", "Guide Multiplicity"),
    ]
    seen_cols = set()
    for col, label in preferred:
        if col in obs_al.columns and col not in seen_cols:
            nunq = obs_al[col].dropna().nunique()
            if 2 <= nunq <= 35:
                dim_candidates.append((col, label))
                seen_cols.add(col)

    for col in obs_al.columns:
        if col in seen_cols or col in {"library_name", "called_guides", "S_score", "G2M_score", "n_guides_ge_0.9"}:
            continue
        s = obs_al[col]
        if s.dtype.name in ("category", "object", "bool") or pd.api.types.is_string_dtype(s):
            nunq = s.dropna().nunique()
            if 2 <= nunq <= 25:
                dim_candidates.append((col, col.replace("_", " ").title()))
                seen_cols.add(col)

    dim_names = [label for _, label in dim_candidates]
    is_twostage = any(p.startswith("case_") or p.startswith("Specific_") for p in programs)

    # Determine stage2 / perturbed pool for case_* programs
    if "condition" in obs_al.columns:
        case_pool_mask = ~obs_al["condition"].astype(str).str.lower().isin(["control", "ntc"])
    elif "target" in obs_al.columns:
        case_pool_mask = ~obs_al["target"].astype(str).str.lower().isin(["control", "ntc"])
    else:
        case_pool_mask = pd.Series(True, index=obs_al.index)

    per_prog_identities: Dict[str, Dict[str, Any]] = {}
    dominant_state: Dict[str, Optional[str]] = {}

    for p in programs:
        if p not in h_al.columns:
            per_prog_identities[p] = {}
            dominant_state[p] = None
            continue

        u_full = pd.to_numeric(h_al[p], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        is_case_prog = is_twostage and (p.startswith("case_") or p.startswith("Specific_"))

        # Active threshold: 25th percentile of positive usages (or > 0.01)
        pos_u = u_full[u_full > 0]
        active_thresh = float(np.percentile(pos_u, 25)) if len(pos_u) >= 10 else 0.01

        prog_dims: Dict[str, Any] = {}
        dom_st = None

        for col, dim_label in dim_candidates:
            # For case_* programs, evaluate enrichment on stage-2 cells (except Condition where showing 0 controls is informative)
            if is_case_prog and dim_label != "Condition" and case_pool_mask.sum() >= 25:
                pool_mask = case_pool_mask.to_numpy(dtype=bool)
                pool_note = "Evaluated within stage-2 perturbed cells (control cells have H = 0 by two-stage construction)."
            else:
                pool_mask = np.ones(len(obs_al), dtype=bool)
                pool_note = (
                    "All cells shown (control cells have H = 0 in stage-2 case programs by construction)."
                    if is_case_prog and dim_label == "Condition"
                    else "Evaluated across all profiled cells."
                )

            u_pool = u_full[pool_mask]
            cats_pool = obs_al.loc[pool_mask, col].astype(str)
            n_pool = len(u_pool)
            if n_pool == 0:
                continue

            n_top = min(150, max(25, int(round(0.10 * n_pool))))
            pos_indices = np.where(u_pool > 0)[0]
            if len(pos_indices) == 0:
                continue
            top_local = pos_indices[np.argsort(u_pool[pos_indices])[::-1][:n_top]]
            top_mask = np.zeros(n_pool, dtype=bool)
            top_mask[top_local] = True
            n_top_actual = int(top_mask.sum())

            rows = []
            # Preserve categorical ordering if Categorical
            raw_series = obs_al[col]
            if isinstance(raw_series.dtype, pd.CategoricalDtype):
                cats_order = [str(c) for c in raw_series.cat.categories if (cats_pool == str(c)).any()]
            else:
                cats_order = cats_pool.value_counts().index.tolist()

            for cat in cats_order:
                c_mask = (cats_pool == cat).to_numpy(dtype=bool)
                n_cat = int(c_mask.sum())
                if n_cat == 0:
                    continue
                pct_pool = 100.0 * n_cat / n_pool
                n_cat_top = int((c_mask & top_mask).sum())
                pct_top = 100.0 * n_cat_top / max(n_top_actual, 1)
                fold_enr = pct_top / max(pct_pool, 0.1)
                mean_u = float(np.mean(u_pool[c_mask]))
                pct_act = 100.0 * float(np.mean(u_pool[c_mask] > active_thresh))
                rows.append([
                    cat,
                    n_cat,
                    round(pct_pool, 1),
                    round(pct_top, 1),
                    round(fold_enr, 2),
                    round(mean_u, 4),
                    round(pct_act, 1),
                ])

            # Pick dominant state from Transcriptional Cell State or Cell Type (highest fold enrichment with >=10% top cells)
            if dim_label in ("Transcriptional Cell State", "Cell Type") and rows:
                elig = [r for r in rows if r[3] >= 8.0] or rows
                best_row = max(elig, key=lambda r: (r[4], r[3]))
                dom_st = f"{best_row[0]} ({best_row[4]:.1f}\u00d7)"

            prog_dims[dim_label] = {"pool_note": pool_note, "rows": rows}

        per_prog_identities[p] = prog_dims
        dominant_state[p] = dom_st

    # Continuous QC & cell-cycle correlates
    qc_candidates = [
        ("pct_counts_mt", "% Mitochondrial"),
        ("pct_counts_ribo", "% Ribosomal"),
        ("n_genes_by_counts", "Detected Genes"),
        ("log1p_total_counts", "UMI Depth (log1p)"),
        ("S_score", "S-Phase Score"),
        ("G2M_score", "G2/M Score"),
    ]
    qc_avail = [(col, lbl) for col, lbl in qc_candidates if col in obs_al.columns]
    per_prog_qc: Dict[str, List[List[Any]]] = {}
    for p in programs:
        if p not in h_al.columns or not qc_avail:
            per_prog_qc[p] = []
            continue
        is_case_prog = is_twostage and (p.startswith("case_") or p.startswith("Specific_"))
        mask = case_pool_mask.to_numpy(dtype=bool) if (is_case_prog and case_pool_mask.sum() >= 25) else np.ones(len(obs_al), dtype=bool)
        u_vec = pd.to_numeric(h_al[p], errors="coerce").fillna(0.0).to_numpy(dtype=float)[mask]
        corrs = []
        if np.std(u_vec) > 1e-8:
            for col, lbl in qc_avail:
                q_vec = pd.to_numeric(obs_al.loc[mask, col], errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(q_vec) & np.isfinite(u_vec)
                if valid.sum() >= 10 and np.std(q_vec[valid]) > 1e-8:
                    r_val = float(np.corrcoef(u_vec[valid], q_vec[valid])[0, 1])
                    if math.isfinite(r_val):
                        corrs.append([lbl, round(r_val, 3)])
        per_prog_qc[p] = corrs

    return per_prog_identities, dim_names, per_prog_qc, dominant_state


# ---------------------------------------------------------------------------
# Vectorized Differential Expression & Gene-Wise Analytics
# ---------------------------------------------------------------------------
def _fast_welch_group(
    X_norm: sparse.csr_matrix,
    X_log: sparse.csr_matrix,
    X_sq: sparse.csr_matrix,
    X_pos: sparse.csr_matrix,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    na, nb = int(mask_a.sum()), int(mask_b.sum())
    ma = np.asarray(X_log[mask_a].mean(axis=0)).ravel()
    mb = np.asarray(X_log[mask_b].mean(axis=0)).ravel()
    va = np.maximum(np.asarray(X_sq[mask_a].mean(axis=0)).ravel() - ma ** 2, 0.0) * (na / max(na - 1, 1))
    vb = np.maximum(np.asarray(X_sq[mask_b].mean(axis=0)).ravel() - mb ** 2, 0.0) * (nb / max(nb - 1, 1))
    se = np.sqrt(va / max(na, 1) + vb / max(nb, 1) + 1e-12)
    t_stat = (ma - mb) / se

    lin_a = np.asarray(X_norm[mask_a].mean(axis=0)).ravel()
    lin_b = np.asarray(X_norm[mask_b].mean(axis=0)).ravel()
    lfc = np.log2((lin_a + 0.1) / (lin_b + 0.1))

    df_num = (va / max(na, 1) + vb / max(nb, 1)) ** 2
    df_den = ((va / max(na, 1)) ** 2) / max(na - 1, 1) + ((vb / max(nb, 1)) ** 2) / max(nb - 1, 1) + 1e-12
    df = np.maximum(df_num / df_den, 1.0)
    pval = 2.0 * stats.t.sf(np.abs(t_stat), df)
    pval = np.where(np.isfinite(pval), pval, 1.0)
    padj = false_discovery_control(pval)
    pct_a = np.asarray(X_pos[mask_a].mean(axis=0)).ravel()
    pct_b = np.asarray(X_pos[mask_b].mean(axis=0)).ravel()
    return lfc, padj, pct_a, pct_b, ma


def compute_gene_explorer_data(
    programs: List[str],
    w_df: pd.DataFrame,
    top_genes_df: pd.DataFrame,
    expr_ctx: Dict[str, Any],
    external_gene_de: pd.DataFrame,
    regulator_targets: List[str],
) -> Tuple[Dict[str, Any], List[int], List[List[Any]], List[List[Any]], Dict[str, bool]]:
    """
    Build gene-wise prevalence, specificity tau, co-program partners, original-data DE,
    and per-cell-state expression profiles.
    """
    has_w_weights = not w_df.empty
    avail_progs = [p for p in programs if (p in w_df.columns if has_w_weights else p in top_genes_df.columns)]

    # Build canonical gene universe
    if has_w_weights:
        w_aligned = w_df[avail_progs].copy()
        gene_names = w_aligned.index.astype(str).tolist()
    elif not top_genes_df.empty:
        seen = set()
        gene_names = []
        for p in avail_progs:
            for g in top_genes_df[p].dropna().tolist():
                gs = str(g).strip()
                if gs and gs not in seen:
                    seen.add(gs)
                    gene_names.append(gs)
    else:
        gene_names = []

    if not gene_names:
        return (
            {
                "names": [], "primary_prog": [], "max_w": [], "tau": [],
                "case_frac": [], "n_top50": [], "n_top300": [], "top_progs": [],
                "global_de": [], "priority_map": {}, "per_target_de": [],
                "cell_expr": [], "co_partners": [], "target_self": {},
            },
            [], [], [],
            {"has_genes": False, "has_w_weights": False, "has_gene_de": False,
             "has_per_target_de": False, "has_cell_expr": False, "has_co_partners": False},
        )

    n_genes = len(gene_names)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    prog_to_idx = {p: i for i, p in enumerate(programs)}
    n_progs = len(avail_progs)

    primary_prog: List[int] = [0] * n_genes
    max_w_list: List[Optional[float]] = [None] * n_genes
    tau_list: List[Optional[float]] = [None] * n_genes
    case_frac_list: List[Optional[float]] = [None] * n_genes
    n_top50_list: List[int] = [0] * n_genes
    n_top300_list: List[int] = [0] * n_genes
    top_progs_list: List[List[List[Any]]] = [[] for _ in range(n_genes)]

    priority_set = set()

    if has_w_weights:
        W_mat = w_aligned.to_numpy(dtype=np.float32)
        # Per-program 1-based rank (1 = highest loading)
        ranks = np.empty_like(W_mat, dtype=np.int32)
        for j in range(n_progs):
            order = np.argsort(W_mat[:, j])[::-1]
            ranks[order, j] = np.arange(1, n_genes + 1, dtype=np.int32)
            for idx_g in order[:150]:
                priority_set.add(int(idx_g))

        max_w_arr = W_mat.max(axis=1)
        argmax_j = W_mat.argmax(axis=1)
        sum_w_arr = W_mat.sum(axis=1)

        if n_progs > 1:
            normed = np.divide(W_mat, np.maximum(max_w_arr[:, None], 1e-12))
            tau_arr = np.sum(1.0 - normed, axis=1) / (n_progs - 1)
            tau_arr = np.where(max_w_arr > 0, tau_arr, 0.0)
        else:
            tau_arr = np.ones(n_genes, dtype=np.float32)

        case_mask_p = np.array([_program_stage(p) == "case" for p in avail_progs], dtype=bool)
        has_both_stages = case_mask_p.any() and (~case_mask_p).any()
        if has_both_stages:
            case_sum = W_mat[:, case_mask_p].sum(axis=1)
            case_frac_arr = np.where(sum_w_arr > 1e-12, case_sum / np.maximum(sum_w_arr, 1e-12), 0.5)
        else:
            case_frac_arr = None

        n_top50_arr = (ranks <= 50).sum(axis=1)
        n_top300_arr = (ranks <= 300).sum(axis=1)

        avail_prog_global_idx = [prog_to_idx[p] for p in avail_progs]
        for i in range(n_genes):
            primary_prog[i] = avail_prog_global_idx[int(argmax_j[i])]
            max_w_list[i] = round(float(max_w_arr[i]), 3)
            tau_list[i] = round(float(tau_arr[i]), 3)
            if case_frac_arr is not None:
                case_frac_list[i] = round(float(case_frac_arr[i]), 3)
            n_top50_list[i] = int(n_top50_arr[i])
            n_top300_list[i] = int(n_top300_arr[i])

            # Top 8 programs for this gene
            top_j = np.argsort(W_mat[i])[::-1][:8]
            tp = []
            for j in top_j:
                wv = float(W_mat[i, j])
                if wv > 0 or len(tp) == 0:
                    tp.append([avail_prog_global_idx[int(j)], round(wv, 3), int(ranks[i, j])])
            top_progs_list[i] = tp
    else:
        # Rank-only mode (Top_Genes sheet)
        gene_ranks: List[List[Tuple[int, int]]] = [[] for _ in range(n_genes)]
        for p in avail_progs:
            p_idx = prog_to_idx[p]
            col_vals = [str(x).strip() for x in top_genes_df[p].dropna().tolist() if str(x).strip()]
            for rk, g in enumerate(col_vals, 1):
                gi = gene_to_idx[g]
                gene_ranks[gi].append((p_idx, rk))
                if rk <= 150:
                    priority_set.add(gi)
        for i in range(n_genes):
            entries = sorted(gene_ranks[i], key=lambda x: x[1])
            if entries:
                primary_prog[i] = entries[0][0]
                n_top50_list[i] = sum(1 for _, rk in entries if rk <= 50)
                n_top300_list[i] = sum(1 for _, rk in entries if rk <= 300)
                top_progs_list[i] = [[p_idx, None, rk] for p_idx, rk in entries[:8]]

    # Include regulator target genes in priority set
    for tgt in regulator_targets:
        if tgt in gene_to_idx:
            priority_set.add(gene_to_idx[tgt])

    # Original-data DE & Cell-State Expression
    global_de_list: List[Any] = []
    per_target_de_list: List[List[List[float]]] = []
    cell_expr_list: List[List[List[float]]] = []
    co_partners_list: List[List[List[Any]]] = []
    target_self: Dict[str, Dict[str, Any]] = {}
    de_targets_meta: List[List[Any]] = []
    cell_expr_groups: List[List[Any]] = []

    has_gene_de = False
    has_per_target_de = False
    has_cell_expr = False
    has_co_partners = False

    if expr_ctx.get("has_expr"):
        obs = expr_ctx["obs"]
        X_norm = expr_ctx["X_norm"]
        X_log = expr_ctx["X_log"]
        X_sq = expr_ctx["X_sq"]
        X_pos = expr_ctx["X_pos"]
        var_names: pd.Index = expr_ctx["var_names"]

        # Map gene_names -> column positions in adata
        adata_pos = np.array([var_names.get_loc(g) if g in var_names else -1 for g in gene_names], dtype=int)
        in_adata = adata_pos >= 0

        # Identify control vs perturbed masks
        ctrl_mask = np.zeros(len(obs), dtype=bool)
        pert_mask = np.zeros(len(obs), dtype=bool)
        if "condition" in obs.columns:
            c_low = obs["condition"].astype(str).str.lower()
            ctrl_mask = c_low.isin(["control", "ntc", "vehicle", "wt", "unstimulated"]).to_numpy(dtype=bool)
            pert_mask = ~ctrl_mask
        elif "target" in obs.columns:
            t_low = obs["target"].astype(str).str.lower()
            ctrl_mask = t_low.isin(["control", "ntc"]).to_numpy(dtype=bool)
            pert_mask = ~ctrl_mask

        if ctrl_mask.sum() >= 3 and pert_mask.sum() >= 3:
            has_gene_de = True
            lfc_all, padj_all, pct_a_all, pct_b_all, mean_a_all = _fast_welch_group(
                X_norm, X_log, X_sq, X_pos, pert_mask, ctrl_mask
            )
            mean_all = np.asarray(X_log.mean(axis=0)).ravel()
            global_de_list = [None] * n_genes
            for i in range(n_genes):
                if in_adata[i]:
                    ai = int(adata_pos[i])
                    p_v = float(padj_all[ai])
                    nl10 = round(-math.log10(max(p_v, 1e-300)), 2)
                    global_de_list[i] = [
                        round(float(lfc_all[ai]), 3),
                        nl10,
                        float(f"{p_v:.2e}"),
                        round(float(pct_a_all[ai]) * 100.0, 1),
                        round(float(pct_b_all[ai]) * 100.0, 1),
                        round(float(mean_all[ai]), 3),
                    ]
            # Add top significant DE genes to priority set
            valid_adata_i = np.where(in_adata)[0]
            sig_sorted = sorted(
                [int(i) for i in valid_adata_i if padj_all[adata_pos[i]] <= 0.05],
                key=lambda i: (padj_all[adata_pos[i]], -abs(lfc_all[adata_pos[i]])),
            )[:1500]
            priority_set.update(sig_sorted)

        # Per-target DE across single perturbations
        if ctrl_mask.sum() >= 3 and "target" in obs.columns:
            tgt_series = obs["target"].astype(str)
            tgt_counts = tgt_series.value_counts()
            single_targets = [
                str(t) for t, cnt in tgt_counts.items()
                if str(t).lower() not in {"control", "ntc", "multi", "unassigned", "nan"} and cnt >= 5
            ]
            if single_targets:
                has_per_target_de = True
                per_tgt_res: List[Tuple[np.ndarray, np.ndarray]] = []
                for tgt in single_targets:
                    t_mask = (tgt_series == tgt).to_numpy(dtype=bool)
                    de_targets_meta.append([tgt, int(t_mask.sum())])
                    lfc_t, padj_t, _, _, _ = _fast_welch_group(X_norm, X_log, X_sq, X_pos, t_mask, ctrl_mask)
                    per_tgt_res.append((lfc_t, padj_t))
                    # Record on-target knockdown efficiency if target gene is in adata
                    if tgt in var_names:
                        tai = int(var_names.get_loc(tgt))
                        target_self[tgt] = {
                            "n_cells": int(t_mask.sum()),
                            "logFC": round(float(lfc_t[tai]), 3),
                            "padj": float(f"{float(padj_t[tai]):.2e}"),
                        }

        # Cell-state and phase expression matrices
        state_masks: List[Tuple[str, str, int, np.ndarray]] = []
        for st_lbl in expr_ctx.get("state_order", []):
            m = (obs["Transcriptional Cell State"].astype(str) == st_lbl).to_numpy(dtype=bool)
            if m.sum() > 0:
                state_masks.append(("Cell State", st_lbl, int(m.sum()), m))
        for ph_lbl in expr_ctx.get("phase_order", []):
            m = (obs["Cell Cycle Phase"].astype(str) == ph_lbl).to_numpy(dtype=bool)
            if m.sum() > 0:
                state_masks.append(("Cell Cycle", ph_lbl, int(m.sum()), m))

        if state_masks:
            has_cell_expr = True
            group_means = []
            group_pcts = []
            for gtype, glbl, gcnt, gmask in state_masks:
                cell_expr_groups.append([gtype, glbl, gcnt])
                group_means.append(np.asarray(X_log[gmask].mean(axis=0)).ravel())
                group_pcts.append(np.asarray(X_pos[gmask].mean(axis=0)).ravel())

    elif not external_gene_de.empty:
        # Support optional external --gene-de table
        has_gene_de = True
        global_de_list = [None] * n_genes
        ext = external_gene_de.copy()
        g_col = next((c for c in ["gene", "Gene", "symbol", "target"] if c in ext.columns), ext.columns[0])
        l_col = next((c for c in ["log2FC", "log2FoldChange", "logFC"] if c in ext.columns), None)
        p_col = next((c for c in ["padj", "FDR", "Adjusted P-value", "pvalue"] if c in ext.columns), None)
        if l_col and p_col:
            for _, r in ext.iterrows():
                g = str(r[g_col])
                if g in gene_to_idx:
                    gi = gene_to_idx[g]
                    pv = float(r[p_col]) if pd.notna(r[p_col]) else 1.0
                    lv = float(r[l_col]) if pd.notna(r[l_col]) else 0.0
                    nl10 = round(-math.log10(max(pv, 1e-300)), 2)
                    global_de_list[gi] = [round(lv, 3), nl10, float(f"{pv:.2e}"), None, None, None]
                    if pv <= 0.05:
                        priority_set.add(gi)

    # Finalize priority list (ordered by max_w descending if available)
    if has_w_weights:
        priority_indices = sorted(priority_set, key=lambda i: -(max_w_list[i] or 0.0))
    else:
        priority_indices = sorted(priority_set)
    priority_map = {str(gi): pi for pi, gi in enumerate(priority_indices)}

    # Populate per_target_de and cell_expr for priority genes
    if has_per_target_de:
        for gi in priority_indices:
            ai = int(adata_pos[gi])
            if ai < 0:
                per_target_de_list.append([])
            else:
                per_target_de_list.append([
                    [round(float(lfc_t[ai]), 2), round(-math.log10(max(float(padj_t[ai]), 1e-300)), 2)]
                    for lfc_t, padj_t in per_tgt_res
                ])

    if has_cell_expr:
        for gi in priority_indices:
            ai = int(adata_pos[gi])
            if ai < 0:
                cell_expr_list.append([])
            else:
                cell_expr_list.append([
                    [round(float(gm[ai]), 2), round(float(gp[ai]) * 100.0, 1)]
                    for gm, gp in zip(group_means, group_pcts)
                ])

    # Co-program partner genes (cosine similarity of W rows within priority set)
    if has_w_weights and len(priority_indices) >= 2 and n_progs >= 2:
        has_co_partners = True
        W_prio = W_mat[priority_indices].astype(np.float32)
        norms = np.linalg.norm(W_prio, axis=1, keepdims=True)
        W_normed = np.divide(W_prio, np.maximum(norms, 1e-12))
        sim_mat = W_normed @ W_normed.T
        np.fill_diagonal(sim_mat, -1.0)
        for pi in range(len(priority_indices)):
            top_k = np.argsort(sim_mat[pi])[::-1][:8]
            co_partners_list.append([
                [int(priority_indices[k]), round(float(sim_mat[pi, k]), 3)]
                for k in top_k if sim_mat[pi, k] > 0.2
            ])

    # Landscape indices (up to 1,800 genes for crisp interactive SVG scatter)
    if has_w_weights:
        scored = sorted(
            priority_indices,
            key=lambda i: (
                -(global_de_list[i][1] if (has_gene_de and i < len(global_de_list) and global_de_list[i]) else 0.0),
                -(max_w_list[i] or 0.0),
            ),
        )
        landscape_idx = scored[:1800]
    else:
        landscape_idx = priority_indices[:1800]

    genes_payload = {
        "names": gene_names,
        "primary_prog": primary_prog,
        "max_w": max_w_list if has_w_weights else [],
        "tau": tau_list if has_w_weights else [],
        "case_frac": case_frac_list if (has_w_weights and any(x is not None for x in case_frac_list)) else [],
        "n_top50": n_top50_list,
        "n_top300": n_top300_list,
        "top_progs": top_progs_list,
        "global_de": global_de_list if has_gene_de else [],
        "priority_map": priority_map,
        "per_target_de": per_target_de_list if has_per_target_de else [],
        "cell_expr": cell_expr_list if has_cell_expr else [],
        "co_partners": co_partners_list if has_co_partners else [],
        "target_self": target_self,
    }

    caps = {
        "has_genes": True,
        "has_w_weights": has_w_weights,
        "has_gene_de": has_gene_de,
        "has_per_target_de": has_per_target_de,
        "has_cell_expr": has_cell_expr,
        "has_co_partners": has_co_partners,
    }

    return genes_payload, landscape_idx, de_targets_meta, cell_expr_groups, caps


# ---------------------------------------------------------------------------
# Run Diagnostics, Single-Cell Embedding Payload, & Executive Summary
# ---------------------------------------------------------------------------
def load_run_diagnostics(outdir: Path) -> Dict[str, Any]:
    """Load run_config.json, pipeline.json, and merged kselect_stage*.json files."""
    diag: Dict[str, Any] = {
        "run_config": {},
        "pipeline": {},
        "kselect": {},
    }

    rc_path = outdir / "results" / "run_config.json"
    if rc_path.exists():
        try:
            diag["run_config"] = json.loads(rc_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    pipe_path = outdir / "pipeline.json"
    if pipe_path.exists():
        try:
            diag["pipeline"] = json.loads(pipe_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    ks_dir = outdir / "kselect"
    if ks_dir.exists():
        stage_rows: Dict[int, Dict[int, Tuple[float, float]]] = {1: {}, 2: {}}
        stage_meta: Dict[int, Dict[str, Any]] = {1: {}, 2: {}}
        for fp in sorted(ks_dir.glob("**/kselect_stage*.json")):
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            st = obj.get("stage")
            if st not in (1, 2):
                continue
            for row in obj.get("rows", []):
                k_val = row.get("K")
                stab = row.get("stability")
                err = row.get("rel_error")
                if k_val is not None and stab is not None and err is not None:
                    stage_rows[st][int(k_val)] = (round(float(stab), 4), round(float(err), 4))
            for mk in ("control_rel_error", "case_rel_error", "residual_energy_fraction", "k1"):
                if mk in obj and obj[mk] is not None:
                    stage_meta[st][mk] = round(float(obj[mk]), 4) if isinstance(obj[mk], float) else obj[mk]

        rc = diag["run_config"]
        kselect_out: Dict[str, Any] = {}
        if stage_rows[1]:
            rows1 = [[k, v[0], v[1]] for k, v in sorted(stage_rows[1].items())]
            kselect_out["stage1"] = {
                "chosen_k": _clean_int(rc.get("k1")),
                "rows": rows1,
            }
        if stage_rows[2]:
            rows2 = [[k, v[0], v[1]] for k, v in sorted(stage_rows[2].items())]
            kselect_out["stage2"] = {
                "chosen_k": _clean_int(rc.get("k2")),
                **stage_meta[2],
                "rows": rows2,
            }
        diag["kselect"] = kselect_out

    return diag


def build_embedding_payload(
    expr_ctx: Dict[str, Any],
    h_df: pd.DataFrame,
    programs: List[str],
    max_cells: int = 3500,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Pack 2D embedding coordinates, categorical group codes, and quantized uint8 H usage."""
    xy_primary = expr_ctx.get("xy_primary")
    xy_pca = expr_ctx.get("xy_pca")
    obs: pd.DataFrame = expr_ctx.get("obs", pd.DataFrame())
    if xy_primary is None or obs.empty:
        return None, False

    n_total = len(obs)
    if n_total > max_cells:
        rng = np.random.default_rng(42)
        keep_idx = np.sort(rng.choice(n_total, size=max_cells, replace=False))
    else:
        keep_idx = np.arange(n_total)

    obs_sub = obs.iloc[keep_idx]
    xy_p_sub = [[round(float(x), 2), round(float(y), 2)] for x, y in xy_primary[keep_idx]]
    xy_pca_sub = (
        [[round(float(x), 2), round(float(y), 2)] for x, y in xy_pca[keep_idx]]
        if xy_pca is not None else None
    )

    groups: Dict[str, Dict[str, Any]] = {}
    group_candidates = [
        ("Transcriptional Cell State", "Transcriptional Cell State"),
        ("Cell Cycle Phase", "Cell Cycle Phase"),
        ("condition", "Condition"),
        ("target", "Perturbation Target"),
    ]
    for col, lbl in group_candidates:
        if col not in obs_sub.columns:
            continue
        s = obs_sub[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cats = [str(c) for c in s.cat.categories if (s.astype(str) == str(c)).any()]
        else:
            cats = s.astype(str).value_counts().index.tolist()
        if len(cats) < 2 or len(cats) > 35:
            continue
        cat_map = {c: i for i, c in enumerate(cats)}
        codes = [cat_map.get(str(v), 0) for v in s.astype(str).tolist()]
        groups[lbl] = {"cats": cats, "codes": codes}

    h_b64 = None
    h_max: List[float] = []
    has_embed_usage = False

    if not h_df.empty and programs:
        h_work = h_df if obs_sub.index.isin(h_df.index).sum() > 0 else h_df.T
        overlap = obs_sub.index.isin(h_work.index).sum()
        if overlap >= min(20, len(obs_sub)):
            h_aligned = h_work.reindex(obs_sub.index).fillna(0.0)
            arr = np.zeros((len(obs_sub), len(programs)), dtype=np.uint8)
            for j, p in enumerate(programs):
                if p in h_aligned.columns:
                    col = pd.to_numeric(h_aligned[p], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    pos = col[col > 0]
                    smax = float(np.percentile(pos, 99.0)) if len(pos) >= 10 else float(np.max(col))
                    if not math.isfinite(smax) or smax <= 1e-8:
                        smax = 1.0
                    h_max.append(round(smax, 4))
                    arr[:, j] = np.clip(np.round(255.0 * col / smax), 0, 255).astype(np.uint8)
                else:
                    h_max.append(1.0)
            h_b64 = base64.b64encode(arr.tobytes(order="C")).decode("ascii")
            has_embed_usage = True

    emb_payload: Dict[str, Any] = {
        "n_cells": int(len(obs_sub)),
        "primary_name": expr_ctx.get("embed_primary_name", "PCA"),
        "xy_primary": xy_p_sub,
        "xy_pca": xy_pca_sub,
        "groups": groups,
        "h_b64": h_b64,
        "h_max": h_max,
    }
    return emb_payload, has_embed_usage


# ---------------------------------------------------------------------------
# Assemble Complete Payload
# ---------------------------------------------------------------------------
def build_report_payload(
    title: str,
    run_label: str,
    programs: List[str],
    w_df: pd.DataFrame,
    top_genes_df: pd.DataFrame,
    top_hweight_df: pd.DataFrame,
    h_df: pd.DataFrame,
    expr_ctx: Dict[str, Any],
    reg_primary: pd.DataFrame,
    reg_secondary: pd.DataFrame,
    primary_reg_label: str,
    secondary_reg_label: str,
    ora_df: pd.DataFrame,
    gsea_df: pd.DataFrame,
    disease_de_df: pd.DataFrame,
    cnmf_df: pd.DataFrame,
    external_gene_de: pd.DataFrame,
    curated_annotations: Dict[str, str],
    advisories: List[Dict[str, str]],
    diagnostics: Optional[Dict[str, Any]] = None,
    padj_thresh: float = 0.05,
    top_n_genes: int = 100,
    top_n_ora: int = 20,
    inputs: Optional[List[Dict[str, Any]]] = None,
    summary_md: str = "",
    figures: Optional[List[List[str]]] = None,
    gene_de_tables: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    # Normalize ORA / GSEA columns
    if not ora_df.empty:
        ora_df = ora_df.rename(columns={
            k: v for k, v in {
                "Program": "program", "Gene_set": "library", "Adjusted P-value": "padj",
                "P-value": "pval", "Odds Ratio": "odds", "Combined Score": "combined",
            }.items() if k in ora_df.columns
        })
        if "Overlap" not in ora_df.columns and "Genes" in ora_df.columns:
            ora_df["Overlap"] = ora_df["Genes"].fillna("").astype(str).apply(
                lambda s: str(len([g for g in s.split(";") if g.strip()])) if s.strip() else "0"
            )
        ora_df["padj"] = pd.to_numeric(ora_df["padj"], errors="coerce")

    if not gsea_df.empty:
        gsea_df = gsea_df.rename(columns={
            k: v for k, v in {"Program": "program", "FDR q-val": "fdr", "Tag %": "tag_pct"}.items()
            if k in gsea_df.columns
        })
        gsea_df["NES"] = pd.to_numeric(gsea_df["NES"], errors="coerce")
        gsea_df["fdr"] = pd.to_numeric(gsea_df["fdr"], errors="coerce")

    if not disease_de_df.empty:
        disease_de_df = disease_de_df.rename(columns={
            k: v for k, v in {
                "Program": "program", "FDR q-val": "fdr",
                "Adjusted P-value": "padj", "Odds Ratio": "odds",
            }.items() if k in disease_de_df.columns
        })

    # Target counts from obs if available
    target_counts: Dict[str, int] = {}
    obs_df: pd.DataFrame = expr_ctx.get("obs", pd.DataFrame())
    if not obs_df.empty and "target" in obs_df.columns:
        target_counts = {str(k): int(v) for k, v in obs_df["target"].value_counts().items()}

    reg_primary = normalize_regulator_df(reg_primary, target_counts)
    reg_secondary = normalize_regulator_df(reg_secondary, target_counts)

    # All regulator targets for gene priority set
    reg_targets = []
    if not reg_primary.empty:
        reg_targets.extend(reg_primary["target"].dropna().astype(str).unique().tolist())
    if not reg_secondary.empty:
        reg_targets.extend(reg_secondary["target"].dropna().astype(str).unique().tolist())

    genes_payload, landscape_idx, de_targets_meta, cell_expr_groups, gene_caps = compute_gene_explorer_data(
        programs=programs,
        w_df=w_df,
        top_genes_df=top_genes_df,
        expr_ctx=expr_ctx,
        external_gene_de=external_gene_de,
        regulator_targets=reg_targets,
    )

    gene_to_idx = {g: i for i, g in enumerate(genes_payload["names"])}

    # Cell identities & QC correlates
    per_prog_identities, identity_dims, per_prog_qc, dominant_state = compute_cell_identities(
        programs=programs, h_df=h_df, obs=obs_df
    )

    # Program-to-program cosine similarity, hierarchical clustering order, & top-50 Jaccard
    similarity_pairs: List[List[Any]] = []
    per_prog_related: Dict[str, List[List[Any]]] = {p: [] for p in programs}
    cos_matrix_payload: Optional[Dict[str, Any]] = None
    avail_w_progs = [p for p in programs if not w_df.empty and p in w_df.columns]
    prog_to_idx = {p: i for i, p in enumerate(programs)}

    if len(avail_w_progs) >= 2:
        W_sub = w_df[avail_w_progs].to_numpy(dtype=np.float32)
        norms = np.linalg.norm(W_sub, axis=0, keepdims=True)
        W_u = np.divide(W_sub, np.maximum(norms, 1e-12))
        cos_mat = W_u.T @ W_u
        top50_sets = [set(w_df[p].nlargest(50).index.astype(str)) for p in avail_w_progs]

        for a_i, pa in enumerate(avail_w_progs):
            sims = []
            for b_i, pb in enumerate(avail_w_progs):
                if a_i == b_i:
                    continue
                r_val = float(cos_mat[a_i, b_i])
                if r_val >= 0.30:
                    ov = len(top50_sets[a_i] & top50_sets[b_i])
                    sims.append([prog_to_idx[pb], round(r_val, 3), ov])
                    if a_i < b_i and r_val >= 0.65:
                        similarity_pairs.append([prog_to_idx[pa], prog_to_idx[pb], round(r_val, 3), ov])
            sims.sort(key=lambda x: -x[1])
            per_prog_related[pa] = sims[:5]
        similarity_pairs.sort(key=lambda x: -x[2])

        # Hierarchical clustering order across full P x P cosine matrix
        full_cos = np.eye(len(programs), dtype=np.float32)
        avail_global_idx = [prog_to_idx[p] for p in avail_w_progs]
        for a_i, ga in enumerate(avail_global_idx):
            for b_i, gb in enumerate(avail_global_idx):
                full_cos[ga, gb] = cos_mat[a_i, b_i]
        dist_mat = 1.0 - np.clip(full_cos, -1.0, 1.0)
        dist_mat = 0.5 * (dist_mat + dist_mat.T)
        np.fill_diagonal(dist_mat, 0.0)
        dist_mat = np.clip(dist_mat, 0.0, 2.0)
        try:
            Z = linkage(squareform(dist_mat, checks=False), method="average")
            order = [int(x) for x in leaves_list(Z)]
        except Exception:
            order = list(range(len(programs)))
        cos_matrix_payload = {
            "order": order,
            "matrix": [[round(float(full_cos[r_i, c_i]), 3) for c_i in range(len(programs))] for r_i in range(len(programs))],
        }

    # Build per-program records
    program_records = []
    n_sig_reg_total = 0
    if not reg_primary.empty and "padj" in reg_primary.columns:
        n_sig_reg_total = int((reg_primary["padj"] <= padj_thresh).sum())
    n_ora_sig_total = int((ora_df["padj"] <= padj_thresh).sum()) if not ora_df.empty and "padj" in ora_df.columns else 0

    def extract_regs(df: pd.DataFrame, prog: str) -> List[List[Any]]:
        if df.empty or "program" not in df.columns:
            return []
        lm_name = xlsx_to_limma_name(prog)
        sub = df[df["program"].astype(str).isin([prog, lm_name])].copy()
        if sub.empty:
            return []
        sub["abs_lfc"] = sub["logFC"].abs()
        sub = sub.sort_values(["padj", "abs_lfc"], ascending=[True, False])
        rows = []
        for _, r in sub.head(80).iterrows():
            rows.append([
                str(r["target"]),
                _clean_float(r["logFC"], 3),
                _clean_p(r["padj"]),
                _clean_int(r.get("n_cells")),
                _clean_int(r.get("n_guides")),
                _clean_float(r.get("t"), 2),
            ])
        return rows

    for i, p in enumerate(programs):
        # Annotation (curated -> top ORA -> "—")
        ann = curated_annotations.get(p, "")
        if not ann and not ora_df.empty and "program" in ora_df.columns:
            sub_o = ora_df[(ora_df["program"].astype(str) == p) & (ora_df["padj"] <= padj_thresh)].sort_values("padj")
            if not sub_o.empty:
                ann = shorten_ora_term(sub_o.iloc[0]["Term"])
        if not ann:
            ann = "\u2014"

        # Top genes [[gene_idx, w, rank]]
        t_genes: List[List[Any]] = []
        if not w_df.empty and p in w_df.columns:
            col_s = w_df[p].dropna().sort_values(ascending=False)
            for rk, (g, wv) in enumerate(col_s.head(top_n_genes).items(), 1):
                gs = str(g)
                if gs in gene_to_idx:
                    t_genes.append([gene_to_idx[gs], round(float(wv), 3), rk])
        elif not top_genes_df.empty and p in top_genes_df.columns:
            for rk, g in enumerate(top_genes_df[p].dropna().tolist()[:top_n_genes], 1):
                gs = str(g).strip()
                if gs in gene_to_idx:
                    t_genes.append([gene_to_idx[gs], None, rk])

        # Hweight regulators
        hw_regs: List[str] = []
        if not top_hweight_df.empty and p in top_hweight_df.columns:
            hw_regs = [str(x).strip() for x in top_hweight_df[p].dropna().tolist() if str(x).strip()][:20]

        # Regulators
        r_prim = extract_regs(reg_primary, p)
        r_sec = extract_regs(reg_secondary, p)

        # ORA
        ora_rows: List[List[Any]] = []
        if not ora_df.empty and "program" in ora_df.columns:
            # Only significant terms: unfiltered top-N made every program look "annotated"
            sub_o = ora_df[(ora_df["program"].astype(str) == p) & (ora_df["padj"] <= padj_thresh)].sort_values("padj").head(top_n_ora)
            for _, r in sub_o.iterrows():
                lib_raw = str(r.get("library", ""))
                lib_short = LIB_SHORT_MAP.get(lib_raw, lib_raw)
                g_list = [g.strip() for g in str(r.get("Genes", "")).split(";") if g.strip()][:25]
                ora_rows.append([
                    str(r.get("Term", "")),
                    lib_short,
                    str(r.get("Overlap", "")),
                    _clean_p(r.get("padj")),
                    _clean_float(r.get("odds"), 2),
                    g_list,
                ])

        # GSEA
        gsea_rows: List[List[Any]] = []
        if not gsea_df.empty and "program" in gsea_df.columns:
            sub_g = gsea_df[
                (gsea_df["program"].astype(str) == p) & (gsea_df["fdr"] <= 0.25)
            ].copy()
            if not sub_g.empty:
                sub_g["abs_nes"] = sub_g["NES"].abs()
                sub_g = sub_g.sort_values(["fdr", "abs_nes"], ascending=[True, False]).head(15)
                for _, r in sub_g.iterrows():
                    leads = [g.strip() for g in str(r.get("Lead_genes", "")).split(";") if g.strip()][:20]
                    gsea_rows.append([
                        str(r.get("Term", "")),
                        _clean_float(r.get("NES"), 2),
                        _clean_p(r.get("fdr")),
                        str(r.get("tag_pct", "")),
                        leads,
                    ])

        # Disease DE enrichment
        dis_rows: List[List[Any]] = []
        if not disease_de_df.empty and "program" in disease_de_df.columns:
            sub_d = disease_de_df[disease_de_df["program"].astype(str) == p]
            for _, r in sub_d.iterrows():
                if "NES" in r and pd.notna(r.get("NES")):
                    fdr_v = float(r.get("fdr", 1.0))
                    if fdr_v <= 0.10:
                        dis_rows.append([
                            str(r.get("_source", "DE GSEA")), "GSEA",
                            str(r.get("Term", "")), _clean_float(r["NES"], 2), _clean_p(fdr_v),
                        ])
                elif "odds" in r and pd.notna(r.get("odds")):
                    padj_v = float(r.get("padj", 1.0))
                    if padj_v <= 0.10:
                        dis_rows.append([
                            str(r.get("_source", "DE ORA")), "ORA",
                            str(r.get("Term", "")), _clean_float(r["odds"], 2), _clean_p(padj_v),
                        ])

        # cNMF match
        cnmf_rows: List[List[Any]] = []
        if not cnmf_df.empty and "program" in cnmf_df.columns:
            sub_c = cnmf_df[cnmf_df["program"].astype(str) == p]
            for _, r in sub_c.iterrows():
                cnmf_rows.append([
                    str(r.get("run", "")),
                    str(r.get("best_cnmf", "")),
                    _clean_float(r.get("r"), 3),
                    _clean_int(r.get("top100_overlap")),
                ])

        program_records.append({
            "idx": i,
            "name": p,
            "stage": _program_stage(p),
            "annotation": ann,
            "top_genes": t_genes,
            "hweight_regs": hw_regs,
            "regs_primary": r_prim,
            "regs_secondary": r_sec,
            "ora": ora_rows,
            "n_ora_sig": int(((ora_df["program"].astype(str) == p) & (ora_df["padj"] <= padj_thresh)).sum())
            if not ora_df.empty and "program" in ora_df.columns else 0,
            "gsea": gsea_rows,
            "disease_de": dis_rows,
            "cnmf": cnmf_rows,
            "related": per_prog_related.get(p, []),
            "cell_identities": per_prog_identities.get(p, {}),
            "qc_correlates": per_prog_qc.get(p, []),
            "dominant_state": dominant_state.get(p),
        })

    n_baseline = sum(1 for pr in program_records if pr["stage"] == "baseline")
    n_case = sum(1 for pr in program_records if pr["stage"] == "case")
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Check whether n_guides or t columns are populated at all
    has_reg_guides = any(
        r[4] is not None
        for pr in program_records
        for r in (pr["regs_primary"] + pr["regs_secondary"])
    )
    has_reg_t = any(
        r[5] is not None
        for pr in program_records
        for r in (pr["regs_primary"] + pr["regs_secondary"])
    )

    # Dense Perturbation x Program bubble heatmap payload
    reg_heatmap_payload: Optional[Dict[str, Any]] = None
    if not reg_primary.empty:
        tgt_stats: Dict[str, Tuple[int, float]] = {}
        prog_has_reg = set()
        for pr in program_records:
            if pr["regs_primary"]:
                prog_has_reg.add(pr["idx"])
            for r in pr["regs_primary"]:
                tgt, _, pv = r[0], r[1], r[2]
                if pv is None:
                    continue
                cur_cnt, cur_min = tgt_stats.get(tgt, (0, 1.0))
                tgt_stats[tgt] = (cur_cnt + (1 if pv <= padj_thresh else 0), min(cur_min, float(pv)))

        if tgt_stats and prog_has_reg:
            sorted_tgts = sorted(tgt_stats.keys(), key=lambda t: (-tgt_stats[t][0], tgt_stats[t][1], t))
            if len(sorted_tgts) > 18:
                sorted_tgts = [t for t in sorted_tgts if t.lower() != "multi"][:18]
            else:
                sorted_tgts = sorted_tgts[:18]
            hm_progs = [pr["idx"] for pr in program_records if pr["idx"] in prog_has_reg]
            hm_cells = []
            for tgt in sorted_tgts:
                row_cells = []
                for pidx in hm_progs:
                    match = next((r for r in program_records[pidx]["regs_primary"] if r[0] == tgt), None)
                    if match and match[1] is not None and match[2] is not None:
                        nl10 = round(-math.log10(max(float(match[2]), 1e-300)), 2)
                        row_cells.append([round(float(match[1]), 3), nl10])
                    else:
                        row_cells.append(None)
                hm_cells.append(row_cells)
            reg_heatmap_payload = {
                "targets": sorted_tgts,
                "prog_indices": hm_progs,
                "cells": hm_cells,
            }

    # Single-cell embedding payload
    emb_payload, has_embed_usage = build_embedding_payload(expr_ctx, h_df, programs)

    # Cohort summary payload
    cohort_payload: Optional[Dict[str, Any]] = None
    if not obs_df.empty:
        cohort_dict: Dict[str, Any] = {"n_total": int(len(obs_df))}
        if "condition" in obs_df.columns:
            vc = obs_df["condition"].astype(str).value_counts()
            cohort_dict["conditions"] = [[str(k), int(v)] for k, v in vc.items()]
        if "Transcriptional Cell State" in obs_df.columns:
            vc = obs_df["Transcriptional Cell State"].value_counts()
            cohort_dict["states"] = [[str(k), int(v)] for k, v in vc.items()]
        if "target" in obs_df.columns:
            vc = obs_df["target"].astype(str).value_counts()
            t_self = genes_payload.get("target_self", {})
            t_rows = []
            for k, v in vc.items():
                kd = t_self.get(str(k))
                t_rows.append([
                    str(k), int(v),
                    kd["logFC"] if kd else None,
                    kd["padj"] if kd else None,
                ])
            cohort_dict["targets"] = t_rows
        cohort_payload = cohort_dict

    # Run diagnostics, kselect, & Executive Summary
    diag = diagnostics or {}
    rc = diag.get("run_config", {})
    pipe = diag.get("pipeline", {})
    kselect_payload = diag.get("kselect") or None

    run_params: List[List[str]] = []
    if rc:
        mode_str = "Two-Stage" if rc.get("mode") == "twostage" else str(rc.get("mode", "DeltaNMF")).title()
        k_str = f"K1={rc.get('k1')}, K2={rc.get('k2')}" if rc.get("k2") else f"K={rc.get('k1')}"
        run_params.append(["Model", f"{mode_str} ({k_str})"])
        if rc.get("ntc_key") and rc.get("case_key"):
            run_params.append(["Split", f"{rc.get('ntc_key')} vs {rc.get('case_key')}"])
        gf = rc.get("gene_filter_info", {})
        if gf.get("input_genes") and gf.get("after_min_cells_filter"):
            run_params.append(["Gene Filter", f"{gf['input_genes']:,} \u2192 {gf['after_min_cells_filter']:,} (min_cells \u2265 {gf.get('min_cells_threshold', 10)})"])
        run_params.append(["Optimization", f"{rc.get('max_iter', '')} epochs \u00b7 lr={rc.get('lr', '')} \u00b7 FM={rc.get('fm', 'none')}"])
    else:
        run_params.append(["Programs", f"{len(programs)} ({n_baseline} baseline, {n_case} case)" if (n_baseline or n_case) else str(len(programs))])
        if len(obs_df) > 0:
            run_params.append(["Cells", f"{len(obs_df):,} profiled"])
        if len(genes_payload["names"]) > 0:
            run_params.append(["Genes", f"{len(genes_payload['names']):,} indexed"])

    highlights: List[Dict[str, Any]] = []
    # Highlight 1: Strongest regulator hit
    best_reg_hit = None
    for pr in program_records:
        for r in pr["regs_primary"]:
            if r[2] is not None and r[2] <= padj_thresh:
                cand = (r[2], -abs(r[1] or 0), pr["idx"], pr["name"], r[0], r[1])
                if best_reg_hit is None or cand < best_reg_hit:
                    best_reg_hit = cand
    if best_reg_hit is not None:
        p_val, _, pidx, pname, tgt, lfc = best_reg_hit
        highlights.append({
            "badge": "Top Regulator",
            "text": f"{tgt} perturbation shifts {pname} (logFC {lfc:+.2f}, padj {p_val:.2e}; {n_sig_reg_total} significant hits total).",
            "prog_idx": pidx,
            "gene": tgt if tgt in gene_to_idx else None,
        })

    # Highlight 2: ORA coverage
    if not ora_df.empty:
        n_ora_p = sum(1 for pr in program_records if pr["ora"])
        best_ora = min(
            ((pr["ora"][0][3], pr["idx"], pr["name"], pr["ora"][0][0]) for pr in program_records if pr["ora"] and pr["ora"][0][3] is not None),
            default=None,
        )
        if best_ora:
            highlights.append({
                "badge": "Pathway Coverage",
                "text": f"{n_ora_p} of {len(programs)} programs have significant ORA terms (strongest: {shorten_ora_term(best_ora[3])} in {best_ora[2]}).",
                "prog_idx": best_ora[1],
            })

    # Highlight 3: Disease DE signature alignment
    dis_hits = [(pr["idx"], pr["name"], d[2], d[3], d[4]) for pr in program_records for d in pr["disease_de"]]
    if dis_hits:
        dis_hits.sort(key=lambda x: (x[4] if x[4] is not None else 1.0))
        top_d = dis_hits[0]
        highlights.append({
            "badge": "Disease Signature",
            "text": f"{len(dis_hits)} program\u2013signature alignments at padj \u2264 0.10 (strongest: {top_d[1]} \u2192 {top_d[2]}, score {top_d[3]:.2f}, padj {top_d[4]:.2e}).",
            "prog_idx": top_d[0],
        })

    # Highlight 4: K-selection signal
    if kselect_payload and "stage2" in kselect_payload:
        s2 = kselect_payload["stage2"]
        if s2.get("case_rel_error") is not None and s2.get("control_rel_error") is not None:
            highlights.append({
                "badge": "Model Fit",
                "text": f"Stage-2 residual error on case cells ({s2['case_rel_error']:.3f}) exceeds baseline fit on controls ({s2['control_rel_error']:.3f}), confirming case-specific transcriptional structure.",
            })

    # Highlight 5: Program conservation
    if similarity_pairs:
        strong_pairs = [sp for sp in similarity_pairs if sp[2] >= 0.70]
        top_sp = similarity_pairs[0]
        highlights.append({
            "badge": "Program Structure",
            "text": f"{len(strong_pairs)} program pairs share high W-loading similarity (r \u2265 0.70), led by {programs[top_sp[0]]} \u2194 {programs[top_sp[1]]} (r = {top_sp[2]:.2f}).",
            "prog_idx": top_sp[0],
        })

    pipe_steps = [
        {
            "label": s.get("label", s.get("id", "")),
            "status": s.get("status", "done"),
            "notes": s.get("notes", []),
        }
        for s in pipe.get("steps", [])
    ]

    executive_payload = {
        "goal": pipe.get("goal") or f"Interactive exploration of {len(programs)} DeltaNMF transcriptional programs across {run_label}.",
        "run_params": run_params,
        "pipeline_steps": pipe_steps,
        "highlights": highlights,
    }

    capabilities = {
        **gene_caps,
        "has_regulators": not reg_primary.empty,
        "has_secondary_regulators": not reg_secondary.empty,
        "has_reg_guides": has_reg_guides,
        "has_reg_t": has_reg_t,
        "has_hweight": not top_hweight_df.empty,
        "has_ora": not ora_df.empty,
        "has_gsea": not gsea_df.empty,
        "has_disease_de": any(len(pr["disease_de"]) > 0 for pr in program_records),
        "has_cnmf_match": any(len(pr["cnmf"]) > 0 for pr in program_records),
        "has_cell_identities": len(identity_dims) > 0,
        "has_qc_correlates": any(len(pr["qc_correlates"]) > 0 for pr in program_records),
        "has_similarity": len(similarity_pairs) > 0 or any(len(pr["related"]) > 0 for pr in program_records),
        "has_kselect": bool(kselect_payload),
        "has_embedding": emb_payload is not None,
        "has_embed_usage": has_embed_usage,
        "has_cos_matrix": cos_matrix_payload is not None,
        "has_reg_heatmap": reg_heatmap_payload is not None,
        "has_cohort": cohort_payload is not None,
        "has_pipeline": len(pipe_steps) > 0,
    }

    payload = {
        "meta": {
            "title": title,
            "run_label": run_label,
            "generated_at": now_str,
            "n_programs": len(programs),
            "n_baseline": n_baseline,
            "n_case": n_case,
            "n_cells": int(len(obs_df)) if not obs_df.empty else (int(len(h_df)) if not h_df.empty else 0),
            "n_genes": len(genes_payload["names"]),
            "padj_thresh": padj_thresh,
            "n_sig_reg_total": n_sig_reg_total,
            "n_ora_sig_total": n_ora_sig_total,
            "primary_reg_label": primary_reg_label,
            "secondary_reg_label": secondary_reg_label,
        },
        "capabilities": capabilities,
        "advisories": advisories,
        "inputs": inputs or [],
        "summary_md": summary_md,
        "figures": figures or [],
        "gene_de_tables": gene_de_tables or [],
        "executive": executive_payload,
        "kselect": kselect_payload,
        "cohort": cohort_payload,
        "embedding": emb_payload,
        "cos_matrix": cos_matrix_payload,
        "reg_heatmap": reg_heatmap_payload,
        "programs": program_records,
        "similarity_pairs": similarity_pairs[:40],
        "identity_dims": identity_dims,
        "de_targets": de_targets_meta,
        "cell_expr_groups": cell_expr_groups,
        "genes": genes_payload,
        "landscape_idx": landscape_idx,
    }
    return sanitize_json(payload)


# ---------------------------------------------------------------------------
# HTML / CSS / JS Self-Contained Explorer Template (Apple HIG Aligned)
# ---------------------------------------------------------------------------
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>__TITLE__</title>
  <style>
    :root {
      --bg-canvas: #EFF1F5;
      --bg-surface: #FFFFFF;
      --bg-subtle: #F4F5F8;
      --bg-elevated: rgba(255, 255, 255, 0.90);
      --text-primary: #14161B;
      --text-secondary: #49505C;
      --text-tertiary: #5F6773;
      --accent: #005BB5;
      --accent-soft: rgba(0, 91, 181, 0.08);
      --accent-border: rgba(0, 91, 181, 0.28);
      --accent-teal: #0B7268;
      --case-fg: #3730A3;
      --case-bg: #EEF2FF;
      --case-border: #C7D2FE;
      --signal-up: #0B6B46;
      --signal-up-soft: rgba(11, 107, 70, 0.09);
      --signal-down: #B91C1C;
      --signal-down-soft: rgba(185, 28, 28, 0.09);
      --border: rgba(20, 22, 27, 0.09);
      --border-strong: rgba(20, 22, 27, 0.18);
      --shadow-sm: 0 1px 2px rgba(20, 22, 27, 0.05);
      --shadow-md: 0 6px 24px rgba(20, 22, 27, 0.09);
      --focus-ring: 0 0 0 2px rgba(0, 91, 181, 0.35);
      --radius-sm: 5px;
      --radius-md: 7px;
      --radius-lg: 10px;
      --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif;
      --font-mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace;
      --chart-1: #005BB5;
      --chart-2: #0B7268;
      --chart-3: #6D28D9;
      --chart-4: #B45309;
      --chart-5: #BE185D;
      --chart-6: #475569;
      --chart-7: #15803D;
      --chart-8: #B91C1C;
    }

    :root[data-theme="dark"] {
      --bg-canvas: #0D0F14;
      --bg-surface: #151820;
      --bg-subtle: #1E222D;
      --bg-elevated: rgba(21, 24, 32, 0.90);
      --text-primary: #F3F5F8;
      --text-secondary: #B4BAC6;
      --text-tertiary: #959CA9;
      --accent: #5CA8FF;
      --accent-soft: rgba(92, 168, 255, 0.12);
      --accent-border: rgba(92, 168, 255, 0.32);
      --accent-teal: #4FD1C5;
      --case-fg: #C7D2FE;
      --case-bg: rgba(99, 102, 241, 0.18);
      --case-border: rgba(165, 180, 252, 0.32);
      --signal-up: #34D399;
      --signal-up-soft: rgba(52, 211, 153, 0.13);
      --signal-down: #FB7185;
      --signal-down-soft: rgba(251, 113, 133, 0.14);
      --border: rgba(243, 245, 248, 0.09);
      --border-strong: rgba(243, 245, 248, 0.20);
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.30);
      --shadow-md: 0 10px 30px rgba(0, 0, 0, 0.50);
      --focus-ring: 0 0 0 2px rgba(92, 168, 255, 0.45);
      --chart-1: #5CA8FF;
      --chart-2: #4FD1C5;
      --chart-3: #A78BFA;
      --chart-4: #F59E0B;
      --chart-5: #F472B6;
      --chart-6: #94A3B8;
      --chart-7: #34D399;
      --chart-8: #FB7185;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      background: var(--bg-canvas);
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    :focus-visible {
      outline: none;
      box-shadow: var(--focus-ring);
    }

    button {
      font-family: inherit;
      font-size: 13px;
      color: inherit;
      cursor: pointer;
    }

    /* Top bar */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      height: 58px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 0 20px;
      background: var(--bg-elevated);
      backdrop-filter: saturate(180%) blur(18px);
      -webkit-backdrop-filter: saturate(180%) blur(18px);
      border-bottom: 1px solid var(--border);
    }

    @media (prefers-reduced-transparency: reduce) {
      .topbar {
        background: var(--bg-surface);
        backdrop-filter: none;
        -webkit-backdrop-filter: none;
      }
    }

    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        transition: none !important;
        animation: none !important;
      }
    }

    .brand {
      display: flex;
      align-items: center;
      min-width: 0;
    }

    .brand-text {
      min-width: 0;
    }

    .brand-title {
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.01em;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .brand-sub {
      font-size: 12px;
      color: var(--text-tertiary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* Segmented control */
    .seg-tabs {
      display: inline-flex;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 2px;
      gap: 2px;
      flex-shrink: 0;
    }

    .seg-tab {
      border: none;
      background: transparent;
      color: var(--text-secondary);
      padding: 5px 12px;
      border-radius: var(--radius-sm);
      font-size: 13px;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background 0.14s ease, color 0.14s ease;
    }

    .seg-tab:hover { color: var(--text-primary); }

    .seg-tab.active {
      background: var(--bg-surface);
      color: var(--text-primary);
      font-weight: 600;
      box-shadow: var(--shadow-sm);
    }

    .count-pill {
      font-size: 12px;
      font-weight: 500;
      color: var(--text-tertiary);
      background: var(--bg-subtle);
      padding: 0 6px;
      border-radius: 4px;
      font-variant-numeric: tabular-nums;
    }

    .seg-tab.active .count-pill {
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 600;
    }

    .topbar-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }

    .back-btn {
      display: none;
      align-items: center;
      gap: 5px;
      padding: 6px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--accent-border);
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 12px;
      font-weight: 600;
    }

    .back-btn.visible { display: inline-flex; }

    .search-trigger {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 11px;
      min-width: 190px;
      justify-content: space-between;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg-surface);
      color: var(--text-tertiary);
      font-size: 13px;
    }

    .search-trigger:hover {
      border-color: var(--border-strong);
      color: var(--text-secondary);
    }

    .kbd {
      font-family: var(--font-mono);
      font-size: 12px;
      padding: 1px 5px;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-secondary);
    }

    /* Main workspace */
    .view { display: none; }
    .view.active { display: block; }

    .container {
      max-width: 1420px;
      margin: 0 auto;
      padding: 20px 24px 48px 24px;
    }

    /* Split layout for Programs & Genes */
    .split-shell {
      display: grid;
      grid-template-columns: 316px minmax(0, 1fr);
      gap: 20px;
      max-width: 1480px;
      margin: 0 auto;
      padding: 18px 20px 48px 20px;
      align-items: start;
    }

    .sidebar {
      position: sticky;
      top: 74px;
      max-height: calc(100vh - 92px);
      display: flex;
      flex-direction: column;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      overflow: hidden;
    }

    .sidebar-head {
      padding: 12px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 8px;
      background: var(--bg-surface);
    }

    .input {
      width: 100%;
      padding: 8px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-primary);
      font-family: inherit;
      font-size: 13px;
    }

    .input::placeholder { color: var(--text-tertiary); }

    .select {
      padding: 6px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-primary);
      font-family: inherit;
      font-size: 13px;
    }

    .pill-row {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }

    .pill-btn {
      padding: 3px 8px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-secondary);
      font-size: 12px;
      font-weight: 500;
    }

    .pill-btn:hover { border-color: var(--border-strong); color: var(--text-primary); }

    .pill-btn.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #FFFFFF;
      font-weight: 600;
    }

    .pill-btn.active:hover {
      background: var(--accent);
      border-color: var(--accent);
      color: #FFFFFF;
    }

    :root[data-theme="dark"] .pill-btn.active,
    :root[data-theme="dark"] .pill-btn.active:hover {
      background: var(--accent);
      border-color: var(--accent);
      color: #0D0F14;
    }

    .sidebar-list {
      overflow-y: auto;
      padding: 6px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .list-item {
      text-align: left;
      width: 100%;
      border: 1px solid transparent;
      background: transparent;
      padding: 8px 10px;
      border-radius: var(--radius-sm);
      display: flex;
      flex-direction: column;
      gap: 2px;
    }

    .list-item:hover { background: var(--bg-subtle); }

    .list-item.active {
      background: var(--accent-soft);
      border-color: var(--accent-border);
    }

    .list-item-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .list-item-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--text-primary);
      font-family: var(--font-mono);
    }

    .list-item-sub {
      font-size: 12px;
      color: var(--text-secondary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .list-item-meta {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      color: var(--text-tertiary);
      font-variant-numeric: tabular-nums;
    }

    /* Cards & surfaces */
    .detail-stack {
      display: flex;
      flex-direction: column;
      gap: 16px;
      min-width: 0;
    }

    .md-body { font-size: 14px; line-height: 1.55; }
    .md-body h3, .md-body h4, .md-body h5 { margin: 18px 0 6px; }
    .md-body ul { padding-left: 20px; margin: 6px 0; }
    .md-body code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
    .fig-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; }
    .fig-grid figure { margin: 0; }
    .fig-grid img { width: 100%; height: auto; border-radius: 8px; background: #fff; }
    .fig-grid figcaption { font-size: 12px; color: var(--text-secondary); margin-top: 4px; }
    .card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 18px 20px;
    }

    .card-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }

    .card-title {
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.01em;
      margin: 0;
    }

    .card-sub {
      font-size: 13px;
      color: var(--text-secondary);
      margin: 2px 0 0 0;
    }

    /* KPI Strip (unified hairline bar, zero nested boxes) */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 0;
      margin-bottom: 16px;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      overflow: hidden;
    }

    .kpi-card {
      background: transparent;
      border: none;
      border-right: 1px solid var(--border);
      border-radius: 0;
      padding: 14px 18px;
    }

    .kpi-card:last-child { border-right: none; }

    .kpi-grid.stat-strip {
      background: transparent;
      border: none;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      border-radius: 0;
    }

    .kpi-grid.stat-strip .kpi-card {
      padding: 12px 14px;
    }

    .kpi-label {
      font-size: 12px;
      font-weight: 500;
      color: var(--text-tertiary);
      margin-bottom: 4px;
    }

    .kpi-val {
      font-size: 22px;
      font-weight: 600;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      color: var(--text-primary);
    }

    .kpi-foot {
      font-size: 12px;
      color: var(--text-secondary);
      margin-top: 2px;
    }

    /* Advisory banner */
    .advisory {
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 12px 16px;
      margin-bottom: 16px;
      font-size: 13px;
      color: var(--text-primary);
    }

    .advisory strong { color: var(--text-primary); }

    /* Two-column dashboard grid */
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }

    /* Hero Card */
    .hero-top {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }

    .hero-title {
      font-size: 22px;
      font-weight: 600;
      letter-spacing: -0.015em;
      margin: 0;
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .hero-sub {
      font-size: 15px;
      color: var(--text-secondary);
      margin: 4px 0 0 0;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 12px;
      font-weight: 500;
      padding: 1px 7px;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }

    .badge-accent {
      background: var(--accent-soft);
      border-color: var(--accent-border);
      color: var(--accent);
      font-weight: 600;
    }

    .badge-case {
      background: var(--case-bg);
      border-color: var(--case-border);
      color: var(--case-fg);
      font-weight: 600;
    }

    .badge-up {
      background: var(--signal-up-soft);
      border-color: transparent;
      color: var(--signal-up);
    }

    .badge-down {
      background: var(--signal-down-soft);
      border-color: transparent;
      color: var(--signal-down);
    }

    .chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }

    .chip-btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 9px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-primary);
      font-size: 12px;
      font-weight: 500;
      font-family: var(--font-mono);
    }

    .chip-btn:hover {
      border-color: var(--accent-border);
      background: var(--accent-soft);
      color: var(--accent);
    }

    /* Tables */
    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
    }

    table.data-tbl {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }

    table.data-tbl th {
      text-align: left;
      padding: 9px 10px;
      background: var(--bg-subtle);
      color: var(--text-secondary);
      font-size: 12px;
      font-weight: 600;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
      user-select: none;
    }

    table.data-tbl th.sortable { cursor: pointer; }
    table.data-tbl th.sortable:hover { color: var(--text-primary); }
    table.data-tbl th.num, table.data-tbl td.num {
      text-align: right;
      font-variant-numeric: tabular-nums;
    }

    table.data-tbl td {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }

    table.data-tbl tbody tr:last-child td { border-bottom: none; }
    table.data-tbl tbody tr:nth-child(even) td { background: rgba(128, 128, 140, 0.03); }
    table.data-tbl tbody tr.clickable { cursor: pointer; }
    table.data-tbl tbody tr.clickable:hover td { background: var(--accent-soft); }

    .mono { font-family: var(--font-mono); }

    .link-btn {
      background: none;
      border: none;
      padding: 0;
      color: var(--accent);
      font-weight: 600;
      font-family: var(--font-mono);
      font-size: 13px;
      text-decoration: underline;
      text-decoration-color: var(--accent-border);
      text-underline-offset: 2px;
    }

    .link-btn:hover { text-decoration-color: var(--accent); }

    /* Bar visualizations */
    .bar-list {
      display: flex;
      flex-direction: column;
      gap: 7px;
    }

    .bar-row {
      display: grid;
      grid-template-columns: 34px minmax(110px, 165px) minmax(0, 1fr) 74px;
      align-items: center;
      gap: 10px;
      padding: 4px 6px;
      border-radius: var(--radius-sm);
    }

    .bar-row.clickable { cursor: pointer; }
    .bar-row.clickable:hover { background: var(--bg-subtle); }

    .bar-rank {
      font-size: 12px;
      color: var(--text-tertiary);
      font-variant-numeric: tabular-nums;
      text-align: right;
    }

    .bar-label {
      font-family: var(--font-mono);
      font-size: 13px;
      font-weight: 600;
      color: var(--text-primary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .bar-track {
      height: 6px;
      background: var(--bg-subtle);
      border-radius: 2px;
      overflow: hidden;
      position: relative;
    }

    .bar-fill {
      height: 100%;
      border-radius: 2px;
      background: var(--accent);
    }

    .bar-val {
      font-size: 12px;
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      color: var(--text-secondary);
      text-align: right;
    }

    /* Diverging zero-centered bar */
    .div-row {
      display: grid;
      grid-template-columns: minmax(110px, 150px) minmax(0, 1fr) 120px;
      align-items: center;
      gap: 10px;
      padding: 4px 6px;
      border-radius: var(--radius-sm);
    }

    .div-row.clickable { cursor: pointer; }
    .div-row.clickable:hover { background: var(--bg-subtle); }

    .div-track {
      height: 8px;
      background: var(--bg-subtle);
      border-radius: 2px;
      position: relative;
      overflow: hidden;
    }

    .div-zero {
      position: absolute;
      left: 50%;
      top: 0;
      bottom: 0;
      width: 1px;
      background: var(--border-strong);
      z-index: 2;
    }

    .div-fill {
      position: absolute;
      top: 1px;
      bottom: 1px;
      border-radius: 2px;
    }

    .div-fill.up { left: 50%; background: var(--signal-up); }
    .div-fill.down { right: 50%; background: var(--signal-down); }

    .sig-up { color: var(--signal-up); font-weight: 600; }
    .sig-down { color: var(--signal-down); font-weight: 600; }

    /* Stacked composition bars */
    .comp-wrap {
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-bottom: 14px;
    }

    .comp-row {
      display: grid;
      grid-template-columns: 150px minmax(0, 1fr);
      align-items: center;
      gap: 12px;
    }

    .comp-label {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-secondary);
    }

    .comp-bar {
      height: 14px;
      border-radius: 3px;
      overflow: hidden;
      display: flex;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
    }

    .comp-seg {
      height: 100%;
      box-sizing: border-box;
      border-right: 1px solid var(--bg-surface);
      transition: width 0.2s ease;
    }
    .comp-seg:last-child { border-right: none; }

    .legend-row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 16px;
      font-size: 12px;
      color: var(--text-secondary);
    }

    .legend-dot {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      display: inline-block;
      margin-right: 5px;
      vertical-align: middle;
    }

    /* QC Correlation strip */
    .qc-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
    }

    /* Sub-tabs inside cards */
    .subtabs {
      display: inline-flex;
      background: var(--bg-subtle);
      padding: 2px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      gap: 2px;
    }

    .subtab {
      border: none;
      background: transparent;
      color: var(--text-secondary);
      padding: 4px 10px;
      border-radius: var(--radius-sm);
      font-size: 12px;
      font-weight: 500;
    }

    .subtab.active {
      background: var(--bg-surface);
      color: var(--text-primary);
      font-weight: 600;
      box-shadow: var(--shadow-sm);
    }

    /* Spotlight Quick-Search modal */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      z-index: 100;
      background: rgba(0, 0, 0, 0.42);
      display: none;
      align-items: flex-start;
      justify-content: center;
      padding-top: 90px;
    }

    .modal-backdrop.open { display: flex; }

    .modal-panel {
      width: min(620px, calc(100vw - 32px));
      background: var(--bg-surface);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      overflow: hidden;
    }

    .modal-input-wrap {
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
    }

    .modal-input {
      width: 100%;
      border: none;
      background: transparent;
      color: var(--text-primary);
      font-size: 16px;
      font-family: inherit;
    }

    .modal-input:focus { outline: none; }

    .modal-results {
      max-height: 380px;
      overflow-y: auto;
      padding: 8px;
    }

    .modal-empty {
      padding: 20px;
      text-align: center;
      color: var(--text-tertiary);
      font-size: 13px;
    }

    /* Landscape SVG */
    .svg-box {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      background: var(--bg-subtle);
      overflow: hidden;
    }

    .empty-note {
      padding: 16px;
      border-radius: var(--radius-md);
      background: var(--bg-subtle);
      color: var(--text-secondary);
      font-size: 13px;
    }

    .muted { color: var(--text-tertiary); }

    /* Executive Summary & Pipeline Strip */
    .exec-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 20px 22px;
      margin-bottom: 16px;
    }

    .exec-goal {
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.01em;
      margin: 0 0 10px 0;
      color: var(--text-primary);
    }

    .finding-list {
      list-style: none;
      padding: 0;
      margin: 12px 0 0 0;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .finding-item {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      color: var(--text-secondary);
    }

    .pipe-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      align-items: center;
    }

    .pipe-step {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 5px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-secondary);
      font-size: 12px;
      font-weight: 500;
    }

    .pipe-step.active, .pipe-step:hover {
      border-color: var(--accent-border);
      background: var(--accent-soft);
      color: var(--accent);
    }

    .pipe-notes {
      margin-top: 8px;
      padding: 10px 12px;
      border-radius: var(--radius-sm);
      background: var(--bg-subtle);
      font-size: 12px;
      color: var(--text-secondary);
    }

    /* Interactive Canvas & Tooltip */
    .canvas-wrap {
      position: relative;
      width: 100%;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      background: var(--bg-subtle);
      overflow: hidden;
    }

    .canvas-wrap canvas {
      display: block;
      width: 100%;
      cursor: crosshair;
    }

    .chart-tooltip {
      position: fixed;
      z-index: 200;
      pointer-events: none;
      display: none;
      max-width: 300px;
      padding: 8px 11px;
      border-radius: var(--radius-sm);
      background: var(--bg-surface);
      color: var(--text-primary);
      border: 1px solid var(--border-strong);
      box-shadow: var(--shadow-md);
      font-size: 12px;
      line-height: 1.4;
    }

    .prog-atlas-split {
      display: grid;
      grid-template-columns: minmax(250px, 340px) minmax(0, 1fr);
      gap: 16px;
      align-items: start;
      margin-bottom: 14px;
    }

    /* Program Explorer (#view-programs) — clean macOS Inspector layout */
    #view-programs .split-shell {
      grid-template-columns: 280px minmax(0, 1fr);
      gap: 18px;
      max-width: 1520px;
      padding: 16px 20px 36px 20px;
    }

    #view-programs .sidebar {
      top: 72px;
      max-height: calc(100vh - 88px);
    }

    #view-programs .sidebar-head {
      padding: 10px 12px;
      gap: 8px;
    }

    #view-programs .sidebar-list {
      padding: 6px;
      gap: 2px;
    }

    #view-programs .list-item {
      padding: 7px 10px;
      gap: 2px;
    }

    #view-programs .detail-stack {
      gap: 14px;
    }

    #view-programs .card {
      padding: 16px 20px;
    }

    #view-programs .card-head {
      gap: 12px;
      margin-bottom: 12px;
    }

    #view-programs .card-title {
      font-size: 15px;
    }

    #view-programs .card-sub {
      font-size: 12px;
      color: var(--text-tertiary);
      margin-top: 2px;
    }

    #view-programs .hero-top {
      gap: 10px;
      margin-bottom: 4px;
    }

    #view-programs .hero-title {
      font-size: 20px;
      gap: 8px;
    }

    #view-programs .hero-sub {
      font-size: 13px;
      color: var(--text-secondary);
      margin: 4px 0 0 0;
    }

    .prog-meta-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 24px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
    }

    .prog-meta-item {
      display: flex;
      flex-direction: column;
      gap: 2px;
      min-width: 0;
    }

    .prog-meta-label {
      font-size: 12px;
      font-weight: 500;
      color: var(--text-tertiary);
    }

    .prog-meta-val {
      font-size: 13px;
      color: var(--text-primary);
      font-variant-numeric: tabular-nums;
    }

    .prog-inline-footer {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      gap: 6px 14px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }

    .prog-inline-footer strong {
      color: var(--text-primary);
      font-weight: 600;
    }

    .gene-inline-list {
      display: inline;
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.5;
      color: var(--text-secondary);
    }

    .gene-inline-link {
      background: none;
      border: none;
      padding: 0;
      color: var(--accent);
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
    }

    .gene-inline-link:hover {
      text-decoration: underline;
      text-underline-offset: 2px;
    }

    #view-programs table.data-tbl {
      font-size: 13px;
    }

    #view-programs table.data-tbl th {
      padding: 7px 10px;
    }

    #view-programs table.data-tbl td {
      padding: 6px 10px;
    }

    #view-programs .table-wrap.prog-table-scroll {
      max-height: 320px;
      overflow-y: auto;
    }

    #view-programs .table-wrap.prog-table-scroll thead th {
      position: sticky;
      top: 0;
      z-index: 2;
      background: var(--bg-subtle);
    }

    .prog-gene-tables {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      align-items: start;
    }

    .prog-gene-tables.single-col {
      grid-template-columns: 1fr;
    }

    .prog-id-split {
      display: grid;
      grid-template-columns: minmax(250px, 310px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }

    .prog-id-left,
    .prog-id-right {
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-width: 0;
    }

    #view-programs .comp-wrap {
      gap: 8px;
      margin-bottom: 0;
    }

    #view-programs .comp-row {
      grid-template-columns: 136px minmax(0, 1fr);
      gap: 10px;
    }

    #view-programs .comp-bar {
      height: 10px;
    }

    #view-programs .legend-row {
      gap: 6px 14px;
    }

    @media (max-width: 1080px) {
      .prog-gene-tables,
      .prog-id-split {
        grid-template-columns: 1fr;
      }
    }

    @media (max-width: 980px) {
      .prog-atlas-split {
        grid-template-columns: 1fr;
      }
      .split-shell,
      #view-programs .split-shell {
        grid-template-columns: 1fr;
      }
      .sidebar {
        position: static;
        max-height: 320px;
      }
      .grid-2 {
        grid-template-columns: 1fr;
      }
      .topbar {
        height: auto;
        flex-wrap: wrap;
        padding: 10px 14px;
      }
      .search-trigger { min-width: 140px; }
    }
    /* ---- Redesign additions ---- */
    table.data-tbl td.num { white-space: nowrap; }

    .list-group-head {
      position: sticky;
      top: -6px;
      z-index: 1;
      padding: 10px 10px 4px;
      background: var(--bg-surface);
      font-size: 12px;
      font-weight: 600;
      color: var(--text-tertiary);
      display: flex;
      justify-content: space-between;
    }


    .src-status { font-size: 12px; font-weight: 600; white-space: nowrap; }
    .src-status.on { color: var(--signal-up); }
    .src-status.off { color: var(--text-tertiary); font-weight: 500; }
    tr.src-missing td { color: var(--text-secondary); }
    .src-file { font-family: var(--font-mono); font-size: 12px; word-break: break-word; }
    .src-detail { display: block; font-size: 12px; color: var(--text-tertiary); }

    details.disclosure > summary {
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      color: var(--text-secondary);
      list-style: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 2px 0;
    }
    details.disclosure > summary::-webkit-details-marker { display: none; }
    details.disclosure > summary::before { content: "\25B8"; font-size: 11px; transition: transform 0.14s ease; }
    details.disclosure[open] > summary::before { transform: rotate(90deg); }
    details.disclosure > summary:hover { color: var(--text-primary); }

    .prev-row {
      display: grid;
      grid-template-columns: 110px minmax(0, 1fr) minmax(80px, 34%) 92px;
      align-items: center;
      gap: 12px;
      padding: 5px 6px;
      border-radius: var(--radius-sm);
      cursor: pointer;
    }
    .prev-row:hover { background: var(--bg-subtle); }
    .prev-name { font-family: var(--font-mono); font-weight: 600; font-size: 13px; }
    .prev-ann { font-size: 12px; color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

    .group-label {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-tertiary);
      margin: 10px 0 2px;
    }
    .group-label:first-child { margin-top: 0; }

    .ctrl-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .ctrl-row label { font-size: 12px; color: var(--text-tertiary); display: inline-flex; align-items: center; gap: 6px; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-text">
        <div class="brand-title" id="app-title">DeltaNMF Explorer</div>
        <div class="brand-sub" id="app-subtitle">Loading...</div>
      </div>
    </div>

    <nav class="seg-tabs" role="tablist" aria-label="Explorer Views">
      <button class="seg-tab active" role="tab" aria-selected="true" data-tab="overview">Summary</button>
      <button class="seg-tab" role="tab" aria-selected="false" data-tab="programs">
        Programs <span class="count-pill" id="tab-count-programs">0</span>
      </button>
      <button class="seg-tab" role="tab" aria-selected="false" data-tab="genes" id="tab-btn-genes">
        Genes <span class="count-pill" id="tab-count-genes">0</span>
      </button>
    </nav>

    <div class="topbar-actions">
      <button class="back-btn" id="back-nav-btn" type="button"></button>
      <button class="pill-btn" id="theme-toggle-btn" type="button" aria-label="Switch color theme">Dark mode</button>
      <button class="search-trigger" id="open-spotlight" type="button" aria-label="Quick search programs and genes">
        <span>Jump to program or gene&hellip;</span>
        <span class="kbd">&#8984;K</span>
      </button>
    </div>
  </header>

  <main>
    <!-- VIEW 1: GENERAL SUMMARY -->
    <section class="view active" id="view-overview" role="tabpanel">
      <div class="container">
        <div id="overview-exec"></div>
        <div class="kpi-grid" id="overview-kpis"></div>
        <div id="overview-advisories"></div>
        <div id="overview-inputs"></div>
        <div id="overview-summary-md"></div>
        <div class="grid-2" id="overview-diagnostics"></div>
        <div id="overview-bubble"></div>
        <div class="grid-2" id="overview-highlights"></div>
        <div class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">All Programs</h2>
              <p class="card-sub">Select a row to open the program.</p>
            </div>
            <input class="input" id="dir-search" style="max-width: 280px;" type="search" placeholder="Filter programs or pathways&hellip;" />
          </div>
          <div class="table-wrap" id="overview-directory"></div>
        </div>
        <div id="overview-gene-de"></div>
        <div id="overview-figures"></div>
      </div>
    </section>

    <!-- VIEW 2: PROGRAM EXPLORER -->
    <section class="view" id="view-programs" role="tabpanel">
      <div class="split-shell">
        <aside class="sidebar" aria-label="Program list">
          <div class="sidebar-head">
            <input class="input" id="prog-search" type="search" placeholder="Search program, gene, pathway&hellip;" />
            <div class="pill-row" id="prog-filters"></div>
          </div>
          <div class="sidebar-list" id="prog-list" role="listbox" aria-label="Programs"></div>
        </aside>
        <div class="detail-stack" id="prog-detail"></div>
      </div>
    </section>

    <!-- VIEW 3: GENE EXPLORER -->
    <section class="view" id="view-genes" role="tabpanel">
      <div class="split-shell">
        <aside class="sidebar" aria-label="Gene list">
          <div class="sidebar-head">
            <input class="input" id="gene-search" type="search" placeholder="Search gene symbol&hellip;" />
            <div class="pill-row" id="gene-filters"></div>
            <select class="select" id="gene-sort" aria-label="Sort genes by"></select>
          </div>
          <div class="sidebar-list" id="gene-list" role="listbox" aria-label="Genes"></div>
        </aside>
        <div class="detail-stack" id="gene-detail"></div>
      </div>
    </section>
  </main>

  <!-- Global Spotlight Search Modal -->
  <div class="modal-backdrop" id="spotlight-modal" role="dialog" aria-modal="true" aria-label="Quick Jump Search">
    <div class="modal-panel">
      <div class="modal-input-wrap">
        <input class="modal-input" id="spotlight-input" type="text" placeholder="Type a program (case_8) or gene (RYR2, TPM1)&hellip;" />
      </div>
      <div class="modal-results" id="spotlight-results"></div>
    </div>
  </div>
  <div class="chart-tooltip" id="chart-tooltip" role="status" aria-live="polite"></div>

  <script id="report-data" type="application/json">__PAYLOAD_JSON__</script>
  <script>
  (function () {
    "use strict";
    const DATA = JSON.parse(document.getElementById("report-data").textContent);
    const CAPS = DATA.capabilities || {};
    const META = DATA.meta || {};
    const PROGS = DATA.programs || [];
    const GENES = DATA.genes || {};

    const CHART_COLORS = [
      "var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)",
      "var(--chart-5)", "var(--chart-6)", "var(--chart-7)", "var(--chart-8)"
    ];
    const PALETTE_LIGHT = ["#005BB5", "#0B7268", "#6D28D9", "#B45309", "#BE185D", "#475569", "#15803D", "#B91C1C"];
    const PALETTE_DARK = ["#5CA8FF", "#4FD1C5", "#A78BFA", "#F59E0B", "#F472B6", "#94A3B8", "#34D399", "#FB7185"];

    const state = {
      tab: "overview",
      progIdx: 0,
      progFilter: "all",
      progQuery: "",
      progTopGenesN: 16,
      progDim: (DATA.identity_dims && DATA.identity_dims[0]) || "",
      progRegSource: "primary",
      progRegPadj: META.padj_thresh || 0.05,
      progRegView: "table",
      progOraView: "table",
      progPathwayTab: CAPS.has_ora ? "ora" : (CAPS.has_gsea ? "gsea" : "disease"),
      geneIdx: 0,
      geneFilter: "priority",
      geneSort: CAPS.has_w_weights ? "max_w" : "n_top50",
      geneQuery: "",
      geneLimit: 150,
      landscapeMode: CAPS.has_gene_de ? "volcano" : "tau",
      volcanoTarget: "global",
      atlasProj: "primary",
      atlasColor: (DATA.embedding && DATA.embedding.groups && Object.keys(DATA.embedding.groups)[0]) || "usage",
      atlasProgIdx: 0,
      diagSubTab: CAPS.has_kselect ? "kselect" : "cohort",
      kselectStage: (DATA.kselect && DATA.kselect.stage2) ? "stage2" : "stage1",
      bubbleScope: "top",
      bubblePadj: 0.05,
      themesSubTab: CAPS.has_ora ? "pathways" : "regulators",
      activePipeStep: -1,
      dirQuery: "",
      dirSort: { col: "idx", asc: true },
      backStack: [],
      theme: "light",
    };

    try {
      const savedTheme = typeof localStorage !== "undefined" && localStorage.getItem("deltanmf_theme");
      if (savedTheme === "dark" || savedTheme === "light") state.theme = savedTheme;
      else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) state.theme = "dark";
    } catch (_) {}
    if (document.documentElement && document.documentElement.setAttribute) {
      document.documentElement.setAttribute("data-theme", state.theme);
    }

    // Pick sensible default program (first case/specific with ORA or regulators, else 0)
    const firstInterestingProg = PROGS.findIndex(p => (p.stage === "case" && (p.ora.length || p.regs_primary.length)));
    if (firstInterestingProg >= 0) {
      state.progIdx = firstInterestingProg;
      state.atlasProgIdx = firstInterestingProg;
    }

    // Pick sensible default gene (first priority gene or index 0)
    if (GENES.names && GENES.names.length > 0) {
      const pKeys = Object.keys(GENES.priority_map || {});
      state.geneIdx = pKeys.length ? Number(pKeys[0]) : 0;
    }

    let USAGE_BYTES = null;
    function getUsageBytes() {
      if (USAGE_BYTES !== null) return USAGE_BYTES;
      const b64 = DATA.embedding && DATA.embedding.h_b64;
      if (!b64 || typeof atob !== "function") return null;
      const bin = atob(b64);
      const u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      USAGE_BYTES = u8;
      return USAGE_BYTES;
    }

    function getThemeTokens() {
      const isDark = state.theme === "dark" || (document.documentElement && document.documentElement.getAttribute && document.documentElement.getAttribute("data-theme") === "dark");
      let cs = null;
      try {
        if (typeof getComputedStyle === "function" && document.documentElement) {
          cs = getComputedStyle(document.documentElement);
        }
      } catch (_) {}
      const pick = (name, lightFb, darkFb) => {
        const v = cs ? cs.getPropertyValue(name).trim() : "";
        return v || (isDark ? darkFb : lightFb);
      };
      return {
        isDark,
        surface: pick("--bg-surface", "#FFFFFF", "#151820"),
        subtle: pick("--bg-subtle", "#F4F5F8", "#1E222D"),
        text: pick("--text-primary", "#14161B", "#F3F5F8"),
        muted: pick("--text-tertiary", "#5F6773", "#959CA9"),
        accent: pick("--accent", "#005BB5", "#5CA8FF"),
        teal: pick("--accent-teal", "#0B7268", "#4FD1C5"),
        up: pick("--signal-up", "#0B6B46", "#34D399"),
        down: pick("--signal-down", "#B91C1C", "#FB7185"),
        border: pick("--border-strong", "rgba(20,22,27,0.18)", "rgba(243,245,248,0.20)"),
        palette: isDark ? PALETTE_DARK : PALETTE_LIGHT,
      };
    }

    function lerpRgb3(c0, c1, c2, t) {
      const clamped = Math.max(0, Math.min(1, t));
      const a = clamped <= 0.5 ? c0 : c1;
      const b = clamped <= 0.5 ? c1 : c2;
      const u = clamped <= 0.5 ? clamped * 2 : (clamped - 0.5) * 2;
      return [
        Math.round(a[0] + (b[0] - a[0]) * u),
        Math.round(a[1] + (b[1] - a[1]) * u),
        Math.round(a[2] + (b[2] - a[2]) * u),
      ];
    }

    function showTip(evt, htmlStr) {
      const tip = document.getElementById("chart-tooltip");
      if (!tip) return;
      tip.innerHTML = htmlStr;
      tip.style.display = "block";
      const pad = 12;
      const vw = typeof window !== "undefined" ? (window.innerWidth || 1200) : 1200;
      const vh = typeof window !== "undefined" ? (window.innerHeight || 800) : 800;
      const left = Math.min((evt.clientX || 0) + pad, vw - 315);
      const top = Math.min((evt.clientY || 0) + pad, vh - 120);
      tip.style.left = `${Math.max(8, left)}px`;
      tip.style.top = `${Math.max(8, top)}px`;
    }

    function hideTip() {
      const tip = document.getElementById("chart-tooltip");
      if (tip) tip.style.display = "none";
    }

    function bindSvgTips(rootEl, onPointClick) {
      if (!rootEl) return;
      rootEl.querySelectorAll("[data-tip]").forEach(el => {
        el.addEventListener("mousemove", evt => showTip(evt, el.getAttribute("data-tip")));
        el.addEventListener("mouseleave", hideTip);
        if (onPointClick) {
          el.addEventListener("click", () => { hideTip(); onPointClick(el); });
        }
      });
    }

    function esc(v) {
      return String(v == null ? "" : v)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function fmtSci(v) {
      if (v == null || isNaN(v)) return "&mdash;";
      if (Number(v) === 0) return "0";  // e.g. permutation FDR below resolution
      return Number(v).toExponential(2);
    }

    function fmtSigned(v, d = 2) {
      if (v == null || isNaN(v)) return "&mdash;";
      const n = Number(v);
      const arrow = n >= 0 ? "&#9650; " : "&#9660; ";
      const cls = n >= 0 ? "sig-up" : "sig-down";
      return `<span class="${cls}">${arrow}${n >= 0 ? "+" : ""}${n.toFixed(d)}</span>`;
    }

    function annotationText(p) {
      return p.annotation && p.annotation !== "\u2014" ? p.annotation : "No significant pathway";
    }

    function stageBadge(stage) {
      if (stage === "case") return `<span class="badge badge-case">Case</span>`;
      if (stage === "baseline") return `<span class="badge">Baseline</span>`;
      return `<span class="badge badge-accent">Program</span>`;
    }

    function pushBackState(label) {
      state.backStack.push({
        tab: state.tab,
        progIdx: state.progIdx,
        geneIdx: state.geneIdx,
        label,
      });
      if (state.backStack.length > 8) state.backStack.shift();
      updateBackButton();
    }

    function updateBackButton() {
      const btn = document.getElementById("back-nav-btn");
      if (!btn) return;
      if (state.backStack.length === 0) {
        btn.classList.remove("visible");
        return;
      }
      const prev = state.backStack[state.backStack.length - 1];
      btn.innerHTML = `&#8592; Back to ${esc(prev.label)}`;
      btn.classList.add("visible");
    }

    function switchTab(tabName) {
      state.tab = tabName;
      document.querySelectorAll(".seg-tab").forEach(btn => {
        const active = btn.dataset.tab === tabName;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".view").forEach(v => {
        v.classList.toggle("active", v.id === `view-${tabName}`);
      });
      if (tabName === "overview") renderOverview();
      if (tabName === "programs") { renderProgramList(); renderProgramDetail(); }
      if (tabName === "genes") { renderGeneList(); renderGeneDetail(); }
    }

    function openProgram(progIdx, fromLabel) {
      if (progIdx < 0 || progIdx >= PROGS.length) return;
      if (fromLabel) pushBackState(fromLabel);
      state.progIdx = progIdx;
      switchTab("programs");
    }

    function openGeneByName(geneName, fromLabel) {
      if (!GENES.names) return;
      const idx = GENES.names.indexOf(geneName);
      if (idx < 0) return;
      if (fromLabel) pushBackState(fromLabel);
      state.geneIdx = idx;
      switchTab("genes");
    }

    function openGeneByIdx(geneIdx, fromLabel) {
      if (!GENES.names || geneIdx < 0 || geneIdx >= GENES.names.length) return;
      if (fromLabel) pushBackState(fromLabel);
      state.geneIdx = geneIdx;
      switchTab("genes");
    }

    // Initialize header
    function initChrome() {
      document.getElementById("app-title").textContent = META.title || "DeltaNMF Explorer";
      const subParts = [META.run_label, `${META.n_programs} programs`];
      if (META.n_cells) subParts.push(`${META.n_cells.toLocaleString()} cells`);
      if (META.n_genes) subParts.push(`${META.n_genes.toLocaleString()} genes`);
      document.getElementById("app-subtitle").textContent = subParts.filter(Boolean).join(" \u00b7 ");
      document.getElementById("tab-count-programs").textContent = String(META.n_programs || 0);
      document.getElementById("tab-count-genes").textContent = (META.n_genes || 0).toLocaleString();
      if (!CAPS.has_genes) {
        document.getElementById("tab-btn-genes").style.display = "none";
      }

      document.querySelectorAll(".seg-tab").forEach(btn => {
        btn.addEventListener("click", () => switchTab(btn.dataset.tab));
      });
      document.getElementById("back-nav-btn").addEventListener("click", () => {
        const prev = state.backStack.pop();
        updateBackButton();
        if (!prev) return;
        state.progIdx = prev.progIdx;
        state.geneIdx = prev.geneIdx;
        switchTab(prev.tab);
      });
    }

    // -----------------------------------------------------------------------
    // CANVAS VISUALIZATIONS (Single-Cell Atlas & Clustered Cosine Matrix)
    // -----------------------------------------------------------------------
    function hexToRgbTuple(hex) {
      const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex || "");
      return m ? [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)] : [24, 24, 27];
    }

    function setupHiDpiCanvas(canvas, wFallback, hCss) {
      const rect = canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : { width: 0 };
      const wCss = Math.max(240, Math.round(rect.width || wFallback));
      const dpr = (typeof window !== "undefined" && window.devicePixelRatio) ? Math.min(window.devicePixelRatio, 2) : 1;
      canvas.width = Math.round(wCss * dpr);
      canvas.height = Math.round(hCss * dpr);
      canvas.style.height = `${hCss}px`;
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { ctx, w: wCss, h: hCss };
    }

    function drawEmbeddingCanvas(canvas, colorMode, projMode, progIdx, hCss = 310) {
      if (!canvas || !DATA.embedding) return;
      const emb = DATA.embedding;
      const coords = (projMode === "pca" && emb.xy_pca) ? emb.xy_pca : emb.xy_primary;
      if (!coords || !coords.length) return;
      const box = setupHiDpiCanvas(canvas, 560, hCss);
      if (!box) return;
      const { ctx, w, h } = box;
      const th = getThemeTokens();

      ctx.fillStyle = th.subtle;
      ctx.fillRect(0, 0, w, h);

      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (let i = 0; i < coords.length; i++) {
        const x = coords[i][0], y = coords[i][1];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
      const pad = 18;
      const spanX = Math.max(maxX - minX, 1e-6);
      const spanY = Math.max(maxY - minY, 1e-6);
      const sx = x => pad + ((x - minX) / spanX) * (w - 2 * pad);
      const sy = y => h - pad - ((y - minY) / spanY) * (h - 2 * pad);

      const ptPx = new Array(coords.length);
      const uBytes = colorMode === "usage" ? getUsageBytes() : null;
      const nProgs = PROGS.length;

      if (colorMode === "usage" && uBytes) {
        const c0 = th.isDark ? [39, 44, 58] : [226, 232, 240];
        const c1 = th.isDark ? [56, 189, 248] : [59, 130, 246];
        const c2 = th.isDark ? [224, 242, 254] : [12, 45, 107];
        const order = new Array(coords.length);
        for (let i = 0; i < coords.length; i++) order[i] = i;
        order.sort((a, b) => uBytes[a * nProgs + progIdx] - uBytes[b * nProgs + progIdx]);
        for (let k = 0; k < order.length; k++) {
          const i = order[k];
          const val = uBytes[i * nProgs + progIdx] / 255.0;
          const t = Math.pow(val, 0.72);
          const [r, g, b] = lerpRgb3(c0, c1, c2, t);
          const cx = sx(coords[i][0]), cy = sy(coords[i][1]);
          ptPx[i] = [cx, cy];
          ctx.fillStyle = `rgba(${r},${g},${b},${0.45 + 0.55 * t})`;
          ctx.beginPath();
          ctx.arc(cx, cy, val > 0.15 ? 2.6 : 2.0, 0, Math.PI * 2);
          ctx.fill();
        }
      } else {
        const grp = (emb.groups && emb.groups[colorMode]) || null;
        const codes = grp ? grp.codes : null;
        for (let i = 0; i < coords.length; i++) {
          const cx = sx(coords[i][0]), cy = sy(coords[i][1]);
          ptPx[i] = [cx, cy];
          const cIdx = codes ? codes[i] : 0;
          ctx.fillStyle = th.palette[cIdx % th.palette.length];
          ctx.globalAlpha = 0.78;
          ctx.beginPath();
          ctx.arc(cx, cy, 2.3, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalAlpha = 1.0;
      }

      // Attach hover hit-testing once per canvas element
      canvas._embMeta = { ptPx, coords, colorMode, progIdx };
      if (!canvas._embBound) {
        canvas._embBound = true;
        canvas.addEventListener("mousemove", evt => {
          const m = canvas._embMeta;
          if (!m) return;
          const r = canvas.getBoundingClientRect();
          const mx = evt.clientX - r.left;
          const my = evt.clientY - r.top;
          let bestI = -1, bestD2 = 120;
          for (let i = 0; i < m.ptPx.length; i++) {
            const dx = m.ptPx[i][0] - mx, dy = m.ptPx[i][1] - my;
            const d2 = dx * dx + dy * dy;
            if (d2 < bestD2) { bestD2 = d2; bestI = i; }
          }
          if (bestI < 0) { hideTip(); return; }
          const lines = [];
          Object.entries(DATA.embedding.groups || {}).forEach(([dim, g]) => {
            lines.push(`<b>${esc(dim)}:</b> ${esc(g.cats[g.codes[bestI]])}`);
          });
          const ub = getUsageBytes();
          if (ub) {
            const rawByte = ub[bestI * PROGS.length + m.progIdx];
            const estVal = (rawByte / 255.0) * (DATA.embedding.h_max[m.progIdx] || 1);
            lines.push(`<b>${esc(PROGS[m.progIdx].name)} usage:</b> ${estVal.toFixed(3)}`);
          }
          showTip(evt, lines.join("<br/>"));
        });
        canvas.addEventListener("mouseleave", hideTip);
      }
    }

    function drawCosMatrixCanvas(canvas) {
      if (!canvas || !DATA.cos_matrix) return;
      const cm = DATA.cos_matrix;
      const ord = cm.order || [];
      const mat = cm.matrix || [];
      const n = ord.length;
      if (!n) return;
      const box = setupHiDpiCanvas(canvas, 440, 320);
      if (!box) return;
      const { ctx, w, h } = box;
      const th = getThemeTokens();

      ctx.fillStyle = th.surface;
      ctx.fillRect(0, 0, w, h);

      const padL = 22, padT = 14, padR = 14, padB = 26;
      const side = Math.min(w - padL - padR, h - padT - padB);
      const x0 = Math.round((w - side) / 2);
      const y0 = padT;
      const cell = side / n;

      const c0 = th.isDark ? [24, 28, 38] : [248, 250, 252];
      const c1 = th.isDark ? [37, 99, 235] : [59, 130, 246];
      const c2 = th.isDark ? [147, 197, 253] : [15, 23, 42];

      for (let r = 0; r < n; r++) {
        const pi = ord[r];
        for (let c = 0; c < n; c++) {
          const pj = ord[c];
          const v = Math.max(0, Math.min(1, mat[pi][pj] || 0));
          const t = Math.pow(v, 0.8);
          const [cr, cg, cb] = lerpRgb3(c0, c1, c2, t);
          ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
          ctx.fillRect(x0 + c * cell, y0 + r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }

      ctx.strokeStyle = th.border;
      ctx.strokeRect(x0, y0, side, side);
      ctx.fillStyle = th.muted;
      ctx.font = "12px " + (typeof navigator !== "undefined" ? "-apple-system, sans-serif" : "sans-serif");
      ctx.textAlign = "center";
      ctx.fillText(`${n} \u00d7 ${n} Programs (Hierarchically Clustered Cosine Similarity)`, x0 + side / 2, y0 + side + 18);

      canvas._cosMeta = { ord, mat, x0, y0, side, cell, n };
      if (!canvas._cosBound) {
        canvas._cosBound = true;
        canvas.addEventListener("mousemove", evt => {
          const m = canvas._cosMeta;
          if (!m) return;
          const r = canvas.getBoundingClientRect();
          const mx = evt.clientX - r.left - m.x0;
          const my = evt.clientY - r.top - m.y0;
          if (mx < 0 || my < 0 || mx >= m.side || my >= m.side) { hideTip(); return; }
          const ci = Math.min(m.n - 1, Math.floor(mx / m.cell));
          const ri = Math.min(m.n - 1, Math.floor(my / m.cell));
          const pa = PROGS[m.ord[ri]], pb = PROGS[m.ord[ci]];
          const sim = m.mat[pa.idx][pb.idx];
          showTip(evt, `<b>${esc(pa.name)}</b> &harr; <b>${esc(pb.name)}</b><br/>Cosine r = <b>${sim.toFixed(3)}</b><br/>${esc(pa.annotation)}`);
        });
        canvas.addEventListener("mouseleave", hideTip);
        canvas.addEventListener("click", evt => {
          const m = canvas._cosMeta;
          if (!m) return;
          const r = canvas.getBoundingClientRect();
          const my = evt.clientY - r.top - m.y0;
          if (my < 0 || my >= m.side) return;
          const ri = Math.min(m.n - 1, Math.floor(my / m.cell));
          hideTip();
          openProgram(m.ord[ri], "Summary");
        });
      }
    }

    // -----------------------------------------------------------------------
    // VIEW 1: GENERAL SUMMARY LANDING PAGE
    // -----------------------------------------------------------------------
    function renderExecutiveCard() {
      const el = document.getElementById("overview-exec");
      if (!el || !DATA.executive) return;
      const ex = DATA.executive;
      const paramBadges = (ex.run_params || []).map(([k, v]) =>
        `<span class="badge"><span class="muted">${esc(k)}:</span> ${esc(v)}</span>`
      ).join("");

      const findingsHtml = (ex.highlights || []).length ? `
        <ul class="finding-list">
          ${ex.highlights.map(h => {
            const jump = h.prog_idx != null
              ? ` <button class="link-btn exec-prog-link" data-pidx="${h.prog_idx}">Inspect ${esc(PROGS[h.prog_idx].name)} &rarr;</button>`
              : (h.gene ? ` <button class="link-btn exec-gene-link" data-gene="${esc(h.gene)}">Inspect ${esc(h.gene)} &rarr;</button>` : "");
            return `<li class="finding-item"><span class="badge badge-accent">${esc(h.badge)}</span><span>${esc(h.text)}${jump}</span></li>`;
          }).join("")}
        </ul>
      ` : "";

      const steps = ex.pipeline_steps || [];
      const pipeHtml = steps.length ? `
        <details class="disclosure" style="margin-top:12px;" ${state.activePipeStep >= 0 ? "open" : ""}>
        <summary>Pipeline steps (${steps.length})</summary>
        <div class="pipe-strip">
          ${steps.map((s, idx) => `
            <button class="pipe-step ${state.activePipeStep === idx ? "active" : ""}" data-pstep="${idx}">
              ${s.status === "done" ? "&#10003;" : "&bull;"} ${esc(s.label)}
            </button>
          `).join("")}
        </div>
        ${state.activePipeStep >= 0 && steps[state.activePipeStep] ? `
          <div class="pipe-notes">
            <strong>${esc(steps[state.activePipeStep].label)}:</strong>
            ${(steps[state.activePipeStep].notes || []).map(n => `<div>&bull; ${esc(n)}</div>`).join("") || "Completed."}
          </div>
        ` : ""}
        </details>
      ` : "";

      el.innerHTML = `
        <div class="exec-card">
          <p class="exec-goal">${esc(ex.goal)}</p>
          <div class="chip-row" style="margin-top:0;">${paramBadges}</div>
          ${findingsHtml}
          ${pipeHtml}
        </div>
      `;

      el.querySelectorAll(".exec-prog-link").forEach(b =>
        b.addEventListener("click", () => openProgram(Number(b.dataset.pidx), "Summary"))
      );
      el.querySelectorAll(".exec-gene-link").forEach(b =>
        b.addEventListener("click", () => openGeneByName(b.dataset.gene, "Summary"))
      );
      el.querySelectorAll(".pipe-step").forEach(b =>
        b.addEventListener("click", () => {
          const i = Number(b.dataset.pstep);
          state.activePipeStep = state.activePipeStep === i ? -1 : i;
          renderExecutiveCard();
        })
      );
    }

    function renderKSelectSvg() {
      const ks = DATA.kselect;
      if (!ks) return "";
      const stKey = ks[state.kselectStage] ? state.kselectStage : (ks.stage2 ? "stage2" : "stage1");
      const st = ks[stKey];
      if (!st || !st.rows || !st.rows.length) return "";
      const rows = st.rows;
      const W = 520, H = 240, padL = 48, padR = 48, padT = 20, padB = 34;
      const ksVals = rows.map(r => r[0]);
      const minK = Math.min(...ksVals), maxK = Math.max(...ksVals);
      const sx = k => padL + ((k - minK) / Math.max(maxK - minK, 1)) * (W - padL - padR);
      const sy = v => H - padB - (Math.max(0, Math.min(1, v))) * (H - padT - padB);

      const stabPts = rows.map(r => `${sx(r[0]).toFixed(1)},${sy(r[1]).toFixed(1)}`).join(" ");
      const errPts = rows.map(r => `${sx(r[0]).toFixed(1)},${sy(r[2]).toFixed(1)}`).join(" ");
      const chosenLine = st.chosen_k != null && st.chosen_k >= minK && st.chosen_k <= maxK
        ? `<line x1="${sx(st.chosen_k).toFixed(1)}" y1="${padT}" x2="${sx(st.chosen_k).toFixed(1)}" y2="${H - padB}" stroke="var(--accent)" stroke-dasharray="4,3" stroke-width="1.5" />
           <text x="${Math.min(sx(st.chosen_k) + 4, W - 95).toFixed(1)}" y="${padT + 12}" fill="var(--accent)" font-size="12" font-weight="600">Chosen K=${st.chosen_k}</text>`
        : "";

      const markers = rows.map(([k, stab, err]) => `
        <circle cx="${sx(k).toFixed(1)}" cy="${sy(stab).toFixed(1)}" r="4.5" fill="var(--accent)" stroke="var(--bg-surface)" stroke-width="1.5"
                data-tip="<b>K = ${k}</b><br/>Stability: ${stab.toFixed(3)}<br/>Rel Error: ${err.toFixed(3)}" style="cursor:pointer;" />
        <rect x="${(sx(k) - 3.5).toFixed(1)}" y="${(sy(err) - 3.5).toFixed(1)}" width="7" height="7" fill="var(--accent-teal)" stroke="var(--bg-surface)" stroke-width="1"
              data-tip="<b>K = ${k}</b><br/>Rel Error: ${err.toFixed(3)}<br/>Stability: ${stab.toFixed(3)}" style="cursor:pointer;" />
        <text x="${sx(k).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="var(--text-secondary)" font-size="12">${k}</text>
      `).join("");

      const residNote = stKey === "stage2" && st.case_rel_error != null
        ? `<div class="chip-row" style="margin-top:8px;"><span class="badge">Stage-1 Control Error: ${st.control_rel_error}</span><span class="badge badge-case">Case Residual Error: ${st.case_rel_error}</span></div>`
        : "";

      return `
        <div class="svg-box">
          <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="K selection stability and reconstruction error">
            ${[0.25, 0.5, 0.75, 1.0].map(v => `
              <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W - padR}" y2="${sy(v).toFixed(1)}" stroke="var(--border)" stroke-dasharray="2,3" />
              <text x="${padL - 6}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" fill="var(--text-tertiary)" font-size="12">${v.toFixed(2)}</text>
            `).join("")}
            <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
            ${chosenLine}
            <polyline fill="none" stroke="var(--accent)" stroke-width="2.2" points="${stabPts}" />
            <polyline fill="none" stroke="var(--accent-teal)" stroke-width="2.0" stroke-dasharray="5,3" points="${errPts}" />
            ${markers}
          </svg>
        </div>
        <div class="legend-row" style="margin-top:8px;">
          <span><span class="legend-dot" style="background:var(--accent);"></span>Stability (silhouette, higher better)</span>
          <span><span class="legend-dot" style="background:var(--accent-teal);"></span>Relative Reconstruction Error (lower better)</span>
        </div>
        ${residNote}
      `;
    }

    function renderCohortHtml() {
      const c = DATA.cohort;
      if (!c) return "";
      const conds = c.conditions || [];
      const condTotal = conds.reduce((s, x) => s + x[1], 0) || 1;
      const condBar = conds.length ? `
        <div style="margin-bottom:12px;">
          <div class="comp-bar">${conds.map(([lbl, cnt], i) => `<div class="comp-seg" title="${esc(lbl)}: ${cnt}" style="width:${(100 * cnt / condTotal).toFixed(1)}%;background:${CHART_COLORS[i % CHART_COLORS.length]};"></div>`).join("")}</div>
          <div class="legend-row" style="margin-top:6px;">${conds.map(([lbl, cnt], i) => `<span><span class="legend-dot" style="background:${CHART_COLORS[i % CHART_COLORS.length]};"></span>${esc(lbl)} (${cnt.toLocaleString()})</span>`).join("")}</div>
        </div>
      ` : "";

      const tgts = (c.targets || []).filter(t => !["control", "ntc"].includes(t[0].toLowerCase())).slice(0, 16);
      const maxT = tgts.length ? Math.max(...tgts.map(t => t[1]), 1) : 1;
      const tgtBars = tgts.length ? `
        <div class="bar-list">
          ${tgts.map(([tName, cnt, kdLfc, kdPadj]) => {
            const kdTag = kdLfc != null ? `KD ${fmtSigned(kdLfc)}` : "";
            return `
              <div class="bar-row" style="grid-template-columns:115px minmax(0,1fr) 120px;">
                <div class="bar-label">${esc(tName)}</div>
                <div class="bar-track"><div class="bar-fill" style="width:${(100 * cnt / maxT).toFixed(1)}%;"></div></div>
                <div class="bar-val">${cnt} ${kdTag ? "&middot; " + kdTag : ""}</div>
              </div>
            `;
          }).join("")}
        </div>
      ` : "";
      return condBar + tgtBars;
    }

    function renderDiagnosticsRow() {
      const el = document.getElementById("overview-diagnostics");
      if (!el) return;
      const cards = [];

      // Left: Interactive Single-Cell Atlas
      if (CAPS.has_embedding && DATA.embedding) {
        const emb = DATA.embedding;
        const grpKeys = Object.keys(emb.groups || {});
        if (state.atlasColor !== "usage" && !grpKeys.includes(state.atlasColor)) {
          state.atlasColor = grpKeys[0] || "usage";
        }
        const colorOpts = [
          ...grpKeys.map(k => `<option value="${esc(k)}" ${state.atlasColor === k ? "selected" : ""}>Color: ${esc(k)}</option>`),
          ...(CAPS.has_embed_usage ? [`<option value="usage" ${state.atlasColor === "usage" ? "selected" : ""}>Color: Program Usage (H)</option>`] : []),
        ].join("");
        const progOpts = CAPS.has_embed_usage && state.atlasColor === "usage"
          ? `<select class="select" id="atlas-prog-sel" aria-label="Program for atlas coloring">${PROGS.map(p => `<option value="${p.idx}" ${state.atlasProgIdx === p.idx ? "selected" : ""}>${esc(p.name)}</option>`).join("")}</select>`
          : "";

        let legendHtml = "";
        if (state.atlasColor === "usage") {
          legendHtml = `<div class="legend-row" style="margin-top:8px;"><span>Low Usage (0) &rarr; High Usage (${esc(PROGS[state.atlasProgIdx].name)})</span></div>`;
        } else if (emb.groups[state.atlasColor]) {
          const cats = emb.groups[state.atlasColor].cats;
          legendHtml = `<div class="legend-row" style="margin-top:8px;">${cats.slice(0, 10).map((c, i) => `<span><span class="legend-dot" style="background:${CHART_COLORS[i % CHART_COLORS.length]};"></span>${esc(c)}</span>`).join("")}${cats.length > 10 ? `<span class="muted">+${cats.length - 10} more</span>` : ""}</div>`;
        }

        cards.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Single-Cell Atlas (${esc(emb.primary_name)})</h2>
                <p class="card-sub">${emb.n_cells.toLocaleString()} cells &middot; hover points for cell state, perturbation, and program usage.</p>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
                <select class="select" id="atlas-color-sel" aria-label="Color cells by">${colorOpts}</select>
                ${progOpts}
                ${emb.xy_pca ? `
                  <div class="subtabs" id="atlas-proj-tabs">
                    <button class="subtab ${state.atlasProj === "primary" ? "active" : ""}" data-proj="primary">${esc(emb.primary_name)}</button>
                    <button class="subtab ${state.atlasProj === "pca" ? "active" : ""}" data-proj="pca">PCA</button>
                  </div>
                ` : ""}
              </div>
            </div>
            <div class="canvas-wrap"><canvas id="overview-atlas-canvas"></canvas></div>
            ${legendHtml}
          </div>
        `);
      }

      // Right: K-Selection & Cohort (or Fallback Regulated Programs Chart)
      if (CAPS.has_kselect || CAPS.has_cohort) {
        if (state.diagSubTab === "kselect" && !CAPS.has_kselect) state.diagSubTab = "cohort";
        if (state.diagSubTab === "cohort" && !CAPS.has_cohort) state.diagSubTab = "kselect";

        const stageBtns = (state.diagSubTab === "kselect" && DATA.kselect && DATA.kselect.stage1 && DATA.kselect.stage2) ? `
          <div class="subtabs" id="kselect-stage-tabs">
            <button class="subtab ${state.kselectStage === "stage1" ? "active" : ""}" data-ks="stage1">Stage 1 (K1)</button>
            <button class="subtab ${state.kselectStage === "stage2" ? "active" : ""}" data-ks="stage2">Stage 2 (K2)</button>
          </div>
        ` : "";

        const modeTabs = (CAPS.has_kselect && CAPS.has_cohort) ? `
          <div class="subtabs" id="diag-mode-tabs">
            <button class="subtab ${state.diagSubTab === "kselect" ? "active" : ""}" data-dt="kselect">K-Selection</button>
            <button class="subtab ${state.diagSubTab === "cohort" ? "active" : ""}" data-dt="cohort">Cohort Breakdown</button>
          </div>
        ` : "";

        cards.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">${state.diagSubTab === "kselect" ? "Model K-Selection &amp; Fit" : "Cohort &amp; Perturbation Counts"}</h2>
                <p class="card-sub">${state.diagSubTab === "kselect" ? "Reproducibility (stability) and reconstruction error across candidate K values." : "Condition split and single-target sample sizes with on-target knockdown."}</p>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;">
                ${stageBtns}
                ${modeTabs}
              </div>
            </div>
            <div id="diag-body">${state.diagSubTab === "kselect" ? renderKSelectSvg() : renderCohortHtml()}</div>
          </div>
        `);
      } else if (CAPS.has_regulators) {
        const thresh = META.padj_thresh || 0.05;
        const ranked = PROGS.map(p => ({
          p,
          n: p.regs_primary.filter(r => r[2] != null && r[2] <= thresh).length,
        })).sort((a, b) => b.n - a.n).slice(0, 12);
        const maxN = ranked.length ? Math.max(ranked[0].n, 1) : 1;
        cards.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Most Regulated Programs</h2>
                <p class="card-sub">Programs with the highest number of significant regulators (padj &le; ${thresh}).</p>
              </div>
            </div>
            <div class="bar-list">
              ${ranked.map(({ p, n }, idx) => `
                <div class="bar-row clickable diag-prog-row" data-pidx="${p.idx}">
                  <div class="bar-rank">${idx + 1}.</div>
                  <div class="bar-label">${esc(p.name)}</div>
                  <div class="bar-track"><div class="bar-fill" style="width:${(100 * n / maxN).toFixed(1)}%"></div></div>
                  <div class="bar-val">${n} hit${n === 1 ? "" : "s"}</div>
                </div>
              `).join("")}
            </div>
          </div>
        `);
      }

      el.innerHTML = cards.join("");
      el.style.display = cards.length ? "grid" : "none";
      if (!cards.length) return;

      const atlasCanvas = document.getElementById("overview-atlas-canvas");
      if (atlasCanvas) drawEmbeddingCanvas(atlasCanvas, state.atlasColor, state.atlasProj, state.atlasProgIdx, 305);

      const cSel = document.getElementById("atlas-color-sel");
      if (cSel) cSel.addEventListener("change", e => { state.atlasColor = e.target.value; renderDiagnosticsRow(); });
      const pSel = document.getElementById("atlas-prog-sel");
      if (pSel) pSel.addEventListener("change", e => { state.atlasProgIdx = Number(e.target.value); renderDiagnosticsRow(); });
      const projTabs = document.getElementById("atlas-proj-tabs");
      if (projTabs) projTabs.querySelectorAll(".subtab").forEach(b => b.addEventListener("click", () => { state.atlasProj = b.dataset.proj; renderDiagnosticsRow(); }));
      const ksTabs = document.getElementById("kselect-stage-tabs");
      if (ksTabs) ksTabs.querySelectorAll(".subtab").forEach(b => b.addEventListener("click", () => { state.kselectStage = b.dataset.ks; renderDiagnosticsRow(); }));
      const dtTabs = document.getElementById("diag-mode-tabs");
      if (dtTabs) dtTabs.querySelectorAll(".subtab").forEach(b => b.addEventListener("click", () => { state.diagSubTab = b.dataset.dt; renderDiagnosticsRow(); }));
      el.querySelectorAll(".diag-prog-row").forEach(b => b.addEventListener("click", () => openProgram(Number(b.dataset.pidx), "Summary")));
      bindSvgTips(document.getElementById("diag-body"));
    }

    function renderBubbleHeatmap() {
      const el = document.getElementById("overview-bubble");
      if (!el) return;
      if (!CAPS.has_reg_heatmap || !DATA.reg_heatmap) { el.innerHTML = ""; return; }
      const hm = DATA.reg_heatmap;
      const targets = hm.targets || [];
      const nl10Cut = -Math.log10(state.bubblePadj);

      // Select columns based on scope
      let colPairs = hm.prog_indices.map((pIdx, ci) => {
        const sigCnt = hm.cells.reduce((acc, row) => acc + (row[ci] && row[ci][1] >= nl10Cut ? 1 : 0), 0);
        const maxNl = hm.cells.reduce((acc, row) => Math.max(acc, row[ci] ? row[ci][1] : 0), 0);
        return { pIdx, ci, sigCnt, maxNl };
      });
      if (state.bubbleScope === "case") colPairs = colPairs.filter(x => PROGS[x.pIdx].stage === "case");
      else if (state.bubbleScope === "baseline") colPairs = colPairs.filter(x => PROGS[x.pIdx].stage === "baseline");
      else colPairs = colPairs.slice().sort((a, b) => (b.sigCnt - a.sigCnt) || (b.maxNl - a.maxNl)).slice(0, 26);

      if (!colPairs.length) {
        colPairs = hm.prog_indices.map((pIdx, ci) => ({ pIdx, ci, sigCnt: 0, maxNl: 0 })).slice(0, 24);
      }

      const cellW = 28, cellH = 22, padL = 115, padT = 82, padR = 80, padB = 22;
      const W = Math.max(420, padL + colPairs.length * cellW + padR);
      const H = padT + targets.length * cellH + padB;

      const colHeaders = colPairs.map((cp, k) => {
        const x = padL + k * cellW + cellW / 2;
        const y = padT - 8;
        const pname = PROGS[cp.pIdx].name;
        return `<text x="${x}" y="${y}" transform="rotate(-45 ${x} ${y})" text-anchor="start" fill="var(--text-secondary)" font-size="12" font-family="var(--font-mono)" style="cursor:pointer;" class="hm-col-lbl" data-pidx="${cp.pIdx}">${esc(pname)}</text>`;
      }).join("");

      const rowLabels = targets.map((t, ri) => {
        const y = padT + ri * cellH + cellH / 2 + 4;
        return `<text x="${padL - 8}" y="${y}" text-anchor="end" fill="var(--text-primary)" font-size="12" font-weight="600" font-family="var(--font-mono)">${esc(t)}</text>`;
      }).join("");

      const bubbles = [];
      for (let ri = 0; ri < targets.length; ri++) {
        for (let k = 0; k < colPairs.length; k++) {
          const cp = colPairs[k];
          const val = hm.cells[ri][cp.ci];
          if (!val) continue;
          const [lfc, nl10] = val;
          const cx = padL + k * cellW + cellW / 2;
          const cy = padT + ri * cellH + cellH / 2;
          const isSig = nl10 >= nl10Cut;
          const rad = Math.max(2.6, Math.min(9.5, 2.2 + Math.min(nl10, 8) * 0.9));
          const col = lfc >= 0 ? "var(--signal-up)" : "var(--signal-down)";
          const op = isSig ? 0.92 : 0.28;
          const padjEst = Math.pow(10, -nl10);
          const tip = `<b>${esc(targets[ri])} &rarr; ${esc(PROGS[cp.pIdx].name)}</b><br/>${esc(PROGS[cp.pIdx].annotation)}<br/>logFC: <b>${lfc >= 0 ? "+" : ""}${lfc.toFixed(2)}</b><br/>padj: ${padjEst.toExponential(1)}${isSig ? " (Significant)" : ""}`;
          bubbles.push(
            `<circle class="hm-bubble" data-pidx="${cp.pIdx}" cx="${cx}" cy="${cy}" r="${rad.toFixed(1)}" fill="${col}" fill-opacity="${op}" ${isSig ? 'stroke="var(--text-primary)" stroke-width="1.3"' : ""} data-tip="${esc(tip)}" style="cursor:pointer;" />`
          );
        }
      }

      el.innerHTML = `
        <div class="card" style="margin-bottom:16px;">
          <div class="card-head">
            <div>
              <h2 class="card-title">Perturbation &times; Program Regulator Map</h2>
              <p class="card-sub">Bubble size encodes &minus;log10(padj); cobalt = activation (+), vermilion = repression (&minus;); dark outline = significant. Click any bubble to inspect the program.</p>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:6px;">
              <div class="subtabs" id="hm-scope-tabs">
                <button class="subtab ${state.bubbleScope === "top" ? "active" : ""}" data-sc="top">Top Regulated</button>
                ${META.n_case > 0 ? `<button class="subtab ${state.bubbleScope === "case" ? "active" : ""}" data-sc="case">Case</button>` : ""}
                ${META.n_baseline > 0 ? `<button class="subtab ${state.bubbleScope === "baseline" ? "active" : ""}" data-sc="baseline">Baseline</button>` : ""}
              </div>
              <div class="subtabs" id="hm-padj-tabs">
                <button class="subtab ${state.bubblePadj === 0.05 ? "active" : ""}" data-hp="0.05">padj &le; 0.05</button>
                <button class="subtab ${state.bubblePadj === 0.01 ? "active" : ""}" data-hp="0.01">padj &le; 0.01</button>
              </div>
            </div>
          </div>
          <div class="svg-box" style="overflow-x:auto;">
            <svg viewBox="0 0 ${W} ${H}" style="min-width:${Math.min(W, 640)}px;width:100%;" role="img" aria-label="Perturbation by program regulator bubble map">
              ${colHeaders}
              ${rowLabels}
              ${bubbles.join("")}
            </svg>
          </div>
        </div>
      `;

      el.querySelectorAll("#hm-scope-tabs .subtab").forEach(b => b.addEventListener("click", () => { state.bubbleScope = b.dataset.sc; renderBubbleHeatmap(); }));
      el.querySelectorAll("#hm-padj-tabs .subtab").forEach(b => b.addEventListener("click", () => { state.bubblePadj = Number(b.dataset.hp); renderBubbleHeatmap(); }));
      el.querySelectorAll(".hm-col-lbl").forEach(t => t.addEventListener("click", () => openProgram(Number(t.dataset.pidx), "Summary")));
      bindSvgTips(el, btn => openProgram(Number(btn.dataset.pidx), "Summary"));
    }

    function renderInputs() {
      const el = document.getElementById("overview-inputs");
      const rows = DATA.inputs || [];
      if (!el || !rows.length) { if (el) el.innerHTML = ""; return; }
      const used = rows.filter(r => r.loaded);
      const missing = rows.filter(r => !r.loaded);
      const row = r => `
        <tr class="${r.loaded ? "" : "src-missing"}">
          <td><span class="src-status ${r.loaded ? "on" : "off"}">${r.loaded ? "&#10003; Used" : "&#9675; Not provided"}</span></td>
          <td><strong>${esc(r.label)}</strong></td>
          <td>${r.loaded
            ? `<span class="src-file">${esc(r.source)}</span>${r.detail ? `<span class="src-detail">${esc(r.detail)}</span>` : ""}`
            : `<span class="src-file muted">${esc(r.where)}</span>`}</td>
          <td style="font-size:12px;">${esc(r.unlocks)}</td>
        </tr>`;
      el.innerHTML = `
        <div class="card" style="margin-bottom:16px;">
          <div class="card-head">
            <div>
              <h2 class="card-title">Data Inputs</h2>
              <p class="card-sub">${used.length} of ${rows.length} input types were used to build this report. Inputs marked Not provided add more panels when you supply them.</p>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-tbl">
              <thead><tr><th>Status</th><th>Input</th><th>Source (or how to add it)</th><th>Powers</th></tr></thead>
              <tbody>${used.map(row).join("")}${missing.map(row).join("")}</tbody>
            </table>
          </div>
        </div>`;
    }

    // Minimal Markdown for SUMMARY.md: headings, bullet lists, pipe tables, **bold**, *italic*, `code`.
    function renderMarkdown(md) {
      const inline = t => esc(t).replace(/\\([*_`|])/g, (m, c) => `&#${c.charCodeAt(0)};`)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
      const out = [];
      let para = [], list = null, table = null;
      const flush = () => {
        if (para.length) { out.push(`<p>${inline(para.join(" "))}</p>`); para = []; }
        if (list) { out.push(`<ul>${list.map(li => `<li>${inline(li)}</li>`).join("")}</ul>`); list = null; }
        if (table) {
          const rows = table.filter(r => !/^\s*\|?\s*:?-{2,}/.test(r))
            .map(r => r.trim().replace(/^\||\|$/g, "").split("|").map(c => inline(c.trim())));
          const [head, ...body] = rows;
          out.push(`<div class="table-wrap"><table class="data-tbl"><thead><tr>${head.map(c => `<th>${c}</th>`).join("")}</tr></thead>
            <tbody>${body.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
          table = null;
        }
      };
      for (const ln of String(md || "").split(/\r?\n/)) {
        const h = ln.match(/^(#{1,4})\s+(.*)/);
        const li = ln.match(/^\s*[-*]\s+(.*)/);
        if (h) { flush(); const lv = Math.min(h[1].length + 2, 6); out.push(`<h${lv}>${inline(h[2])}</h${lv}>`); }
        else if (/^\s*\|/.test(ln)) { if (!table) { flush(); table = []; } table.push(ln); }
        else if (li) { if (!list) { flush(); list = []; } list.push(li[1]); }
        else if (!ln.trim()) flush();
        else if (list && /^\s+/.test(ln)) list[list.length - 1] += " " + ln.trim();
        else { if (list || table) flush(); para.push(ln.trim()); }
      }
      flush();
      return out.join("");
    }

    function renderSummaryMd() {
      const el = document.getElementById("overview-summary-md");
      if (!el) return;
      el.innerHTML = DATA.summary_md ? `
        <div class="card" style="margin-bottom:16px;">
          <div class="card-head"><div>
            <h2 class="card-title">Analysis Summary</h2>
            <p class="card-sub">SUMMARY.md written at the end of the analysis: decisions, programs, hits and caveats.</p>
          </div></div>
          <div class="md-body">${renderMarkdown(DATA.summary_md)}</div>
        </div>` : "";
    }

    function renderGeneDE() {
      const el = document.getElementById("overview-gene-de");
      if (!el) return;
      el.innerHTML = (DATA.gene_de_tables || []).map(t => `
        <div class="card" style="margin-top:16px;">
          <div class="card-head"><div>
            <h2 class="card-title">Gene Differential Expression &middot; ${esc(t.label)}</h2>
            <p class="card-sub">de.py: genes at padj &le; ${META.padj_thresh} per group, top genes by log2 fold change.</p>
          </div></div>
          <div class="table-wrap"><table class="data-tbl">
            <thead><tr><th>Group</th><th>Up</th><th>Down</th><th>Top up</th><th>Top down</th></tr></thead>
            <tbody>${t.rows.length ? t.rows.map(([g, nu, nd, tu, td]) => `<tr><td><strong>${esc(g)}</strong></td><td>${nu}</td><td>${nd}</td>
              <td style="font-size:12px;">${esc(tu.join(", "))}</td><td style="font-size:12px;">${esc(td.join(", "))}</td></tr>`).join("")
              : `<tr><td colspan="5">No gene passed padj &le; ${META.padj_thresh}.</td></tr>`}</tbody>
          </table></div>
        </div>`).join("");
    }

    function renderFigures() {
      const el = document.getElementById("overview-figures");
      if (!el) return;
      const figs = DATA.figures || [];
      el.innerHTML = figs.length ? `
        <div class="card" style="margin-top:16px;">
          <div class="card-head"><div>
            <h2 class="card-title">Figures</h2>
            <p class="card-sub">PNG files from the figures/ folder (plots.py).</p>
          </div></div>
          <div class="fig-grid">${figs.map(([name, src]) => `
            <figure><img src="${src}" alt="${esc(name)}" loading="lazy" /><figcaption>${esc(name)}</figcaption></figure>`).join("")}</div>
        </div>` : "";
    }

    function renderOverview() {
      renderExecutiveCard();

      // KPIs
      const kpis = [];
      const stageDesc = (META.n_baseline || META.n_case)
        ? `${META.n_baseline} baseline + ${META.n_case} case`
        : "Factorized programs";
      kpis.push({ label: "Programs", val: META.n_programs, foot: stageDesc });
      if (META.n_cells) {
        kpis.push({ label: "Single Cells", val: META.n_cells.toLocaleString(), foot: `${META.n_genes.toLocaleString()} genes indexed` });
      } else if (META.n_genes) {
        kpis.push({ label: "Indexed Genes", val: META.n_genes.toLocaleString(), foot: "W-matrix / top loadings" });
      }
      if (CAPS.has_regulators) {
        kpis.push({
          label: `Significant Regulators`,
          val: META.n_sig_reg_total.toLocaleString(),
          foot: `${META.primary_reg_label} (padj \u2264 ${META.padj_thresh})`,
        });
      }
      if (CAPS.has_ora) {
        const nOraProgs = PROGS.filter(p => p.ora.length > 0).length;
        kpis.push({ label: "ORA-Annotated Programs", val: `${nOraProgs} / ${PROGS.length}`, foot: `${META.n_ora_sig_total} significant terms` });
      }
      if (CAPS.has_cell_identities) {
        const stateDim = (DATA.identity_dims || [])[0] || "Cell Identities";
        kpis.push({ label: "Identity Dimensions", val: (DATA.identity_dims || []).length, foot: `Primary: ${stateDim}` });
      }
      document.getElementById("overview-kpis").innerHTML = kpis.map(k => `
        <div class="kpi-card">
          <div class="kpi-label">${esc(k.label)}</div>
          <div class="kpi-val">${esc(k.val)}</div>
          <div class="kpi-foot">${esc(k.foot)}</div>
        </div>
      `).join("");

      // Advisories
      document.getElementById("overview-advisories").innerHTML = (DATA.advisories || []).map(a => `
        <div class="advisory">
          <strong>${esc(a.title)}:</strong> ${esc(a.body)}
        </div>
      `).join("");

      renderInputs();
      renderSummaryMd();
      renderGeneDE();
      renderFigures();
      renderDiagnosticsRow();
      renderBubbleHeatmap();

      // Highlights Row (Clustered Similarity Matrix + Biological Themes / Cross-Program Regulators)
      const hiEl = document.getElementById("overview-highlights");
      const cards = [];

      if (CAPS.has_cos_matrix && DATA.cos_matrix) {
        const pairs = (DATA.similarity_pairs || []).slice(0, 6);
        cards.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Program Similarity Matrix</h2>
                <p class="card-sub">Hierarchically clustered W-loading cosine similarity across all ${PROGS.length} programs. Click any cell to open the program.</p>
              </div>
            </div>
            <div class="canvas-wrap"><canvas id="overview-cos-canvas"></canvas></div>
            ${pairs.length ? `
              <div class="chip-row" style="margin-top:10px;">
                <span class="muted" style="font-size:12px;align-self:center;">Top pairs:</span>
                ${pairs.map(([a, b, r]) =>
                  `<button class="chip-btn ov-prog-link" data-pidx="${a}">${esc(PROGS[a].name)} &harr; ${esc(PROGS[b].name)} <span class="muted">r=${r.toFixed(2)}</span></button>`
                ).join("")}
              </div>
            ` : ""}
          </div>
        `);
      } else if (CAPS.has_similarity) {
        const pairs = (DATA.similarity_pairs || []).slice(0, 10);
        cards.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Shared / Re-learned Program Pairs</h2>
                <p class="card-sub">Pairs with highest W-matrix cosine similarity (r &ge; 0.65).</p>
              </div>
            </div>
            ${pairs.length ? `
              <div class="table-wrap">
                <table class="data-tbl">
                  <thead><tr><th>Program A</th><th>Program B</th><th class="num">Cosine r</th><th class="num">Top-50 Overlap</th></tr></thead>
                  <tbody>
                    ${pairs.map(([a, b, r, ov]) => `
                      <tr>
                        <td><button class="link-btn ov-prog-link" data-pidx="${a}">${esc(PROGS[a].name)}</button></td>
                        <td><button class="link-btn ov-prog-link" data-pidx="${b}">${esc(PROGS[b].name)}</button></td>
                        <td class="num mono">${r.toFixed(3)}</td>
                        <td class="num mono">${ov} / 50</td>
                      </tr>
                    `).join("")}
                  </tbody>
                </table>
              </div>
            ` : `<div class="empty-note">No program pairs exceed cosine similarity 0.65.</div>`}
          </div>
        `);
      }

      if (CAPS.has_ora || CAPS.has_regulators) {
        if (state.themesSubTab === "pathways" && !CAPS.has_ora) state.themesSubTab = "regulators";
        if (state.themesSubTab === "regulators" && !CAPS.has_regulators) state.themesSubTab = "pathways";

        let themeBody = "";
        if (state.themesSubTab === "pathways" && CAPS.has_ora) {
          const termMap = new Map();
          PROGS.forEach(p => {
            p.ora.slice(0, 5).forEach(([term, lib, ov, padj]) => {
              if (padj == null || padj > 0.05) return;
              const shortT = term.replace(/\s*\(GO:\d+\)\s*$/, "").trim();
              if (!termMap.has(shortT)) termMap.set(shortT, { term: shortT, progs: [], bestPadj: padj, bestPIdx: p.idx });
              const e = termMap.get(shortT);
              if (!e.progs.includes(p.idx)) e.progs.push(p.idx);
              if (padj < e.bestPadj) { e.bestPadj = padj; e.bestPIdx = p.idx; }
            });
          });
          const topTerms = Array.from(termMap.values())
            .sort((a, b) => (a.bestPadj - b.bestPadj) || (b.progs.length - a.progs.length))
            .slice(0, 12);
          if (topTerms.length) {
            const maxNl = Math.max(...topTerms.map(t => Math.min(25, -Math.log10(Math.max(t.bestPadj, 1e-25)))), 2);
            const W = 540, rowH = 26, padL = 220, padR = 52, padT = 14, padB = 26;
            const H = padT + topTerms.length * rowH + padB;
            const sx = nl => padL + (nl / maxNl) * (W - padL - padR);
            themeBody = `
              <div class="svg-box">
                <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Top enriched pathway lollipop chart">
                  <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
                  ${topTerms.map((t, i) => {
                    const y = padT + i * rowH + rowH / 2;
                    const nl = Math.min(25, -Math.log10(Math.max(t.bestPadj, 1e-25)));
                    const x = sx(nl);
                    const rad = Math.min(8, 3.5 + t.progs.length * 0.9);
                    const lbl = t.term.length > 30 ? t.term.slice(0, 29) + "\u2026" : t.term;
                    const tip = `<b>${esc(t.term)}</b><br/>Best padj: ${t.bestPadj.toExponential(2)} (${esc(PROGS[t.bestPIdx].name)})<br/>Found in ${t.progs.length} program(s)`;
                    return `
                      <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--text-primary)" font-size="12">${esc(lbl)}</text>
                      <line x1="${padL}" y1="${y}" x2="${x.toFixed(1)}" y2="${y}" stroke="var(--accent-teal)" stroke-width="2" />
                      <circle class="lolli-pt" data-pidx="${t.bestPIdx}" cx="${x.toFixed(1)}" cy="${y}" r="${rad.toFixed(1)}" fill="var(--accent-teal)" data-tip="${esc(tip)}" style="cursor:pointer;" />
                      <text x="${(x + rad + 5).toFixed(1)}" y="${y + 4}" fill="var(--text-tertiary)" font-size="12">${t.progs.length}p</text>
                    `;
                  }).join("")}
                  <text x="${((padL + W - padR) / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="var(--text-secondary)" font-size="12">&minus;log10(best padj)</text>
                </svg>
              </div>
            `;
          } else {
            themeBody = `<div class="empty-note">No significant ORA pathways at padj &le; 0.05.</div>`;
          }
        } else if (CAPS.has_regulators) {
          const regMap = new Map();
          const thresh = META.padj_thresh || 0.05;
          PROGS.forEach(p => {
            p.regs_primary.forEach(r => {
              const [tgt, lfc, padj] = r;
              if (padj == null || padj > thresh) return;
              if (!regMap.has(tgt)) regMap.set(tgt, { target: tgt, progs: [], bestPadj: padj });
              const e = regMap.get(tgt);
              e.progs.push(p.idx);
              if (padj < e.bestPadj) e.bestPadj = padj;
            });
          });
          const recurring = Array.from(regMap.values()).sort((a, b) => (b.progs.length - a.progs.length) || (a.bestPadj - b.bestPadj)).slice(0, 12);
          const maxCnt = recurring.length ? recurring[0].progs.length : 1;
          themeBody = recurring.length ? `
            <div class="bar-list">
              ${recurring.map((r, idx) => `
                <div class="bar-row">
                  <div class="bar-rank">${idx + 1}.</div>
                  <div class="bar-label">
                    ${GENES.names && GENES.names.includes(r.target)
                      ? `<button class="link-btn ov-gene-link" data-gene="${esc(r.target)}">${esc(r.target)}</button>`
                      : esc(r.target)}
                  </div>
                  <div class="bar-track"><div class="bar-fill" style="width:${(100 * r.progs.length / maxCnt).toFixed(1)}%"></div></div>
                  <div class="bar-val">${r.progs.length} prog${r.progs.length === 1 ? "" : "s"}</div>
                </div>
              `).join("")}
            </div>
          ` : `<div class="empty-note">No regulators reach padj &le; ${thresh}.</div>`;
        }

        const themeTabs = (CAPS.has_ora && CAPS.has_regulators) ? `
          <div class="subtabs" id="themes-subtabs">
            <button class="subtab ${state.themesSubTab === "pathways" ? "active" : ""}" data-th="pathways">Enriched Pathways</button>
            <button class="subtab ${state.themesSubTab === "regulators" ? "active" : ""}" data-th="regulators">Pleiotropic Regulators</button>
          </div>
        ` : "";

        cards.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">${state.themesSubTab === "pathways" ? "Dominant Biological Themes (ORA)" : "Cross-Program Regulators"}</h2>
                <p class="card-sub">${state.themesSubTab === "pathways" ? "Top enriched GO/pathway terms; dot size shows # programs sharing the term." : "Perturbations shifting the most programs."}</p>
              </div>
              ${themeTabs}
            </div>
            ${themeBody}
          </div>
        `);
      }

      hiEl.innerHTML = cards.join("");
      hiEl.style.display = cards.length ? "grid" : "none";

      const cosCanvas = document.getElementById("overview-cos-canvas");
      if (cosCanvas) drawCosMatrixCanvas(cosCanvas);
      const tTabs = document.getElementById("themes-subtabs");
      if (tTabs) tTabs.querySelectorAll(".subtab").forEach(b => b.addEventListener("click", () => { state.themesSubTab = b.dataset.th; renderOverview(); }));
      bindSvgTips(hiEl, el => openProgram(Number(el.dataset.pidx), "Summary"));

      renderDirectory();
    }

    function renderDirectory() {
      const q = state.dirQuery.trim().toLowerCase();
      const rows = PROGS.filter(p => {
        if (!q) return true;
        const gStr = p.top_genes.slice(0, 10).map(x => GENES.names[x[0]] || "").join(" ").toLowerCase();
        const rStr = p.regs_primary.slice(0, 5).map(x => x[0]).join(" ").toLowerCase();
        return p.name.toLowerCase().includes(q) || p.annotation.toLowerCase().includes(q) || gStr.includes(q) || rStr.includes(q);
      });

      const thresh = META.padj_thresh || 0.05;
      const getSortVal = (p, col) => {
        if (col === "name") return p.name;
        if (col === "stage") return p.stage;
        if (col === "n_reg") return p.regs_primary.filter(r => r[2] != null && r[2] <= thresh).length;
        if (col === "n_ora") return p.n_ora_sig || p.ora.length;
        return p.idx;
      };
      rows.sort((a, b) => {
        const va = getSortVal(a, state.dirSort.col);
        const vb = getSortVal(b, state.dirSort.col);
        const cmp = typeof va === "number" ? va - vb : String(va).localeCompare(String(vb));
        return state.dirSort.asc ? cmp : -cmp;
      });

      const dirEl = document.getElementById("overview-directory");
      dirEl.innerHTML = `
        <table class="data-tbl">
          <thead>
            <tr>
              <th class="sortable" data-sort="name">Program</th>
              <th class="sortable" data-sort="stage">Stage</th>
              <th>Annotation</th>
              ${CAPS.has_genes ? `<th>Top 5 Genes</th>` : ""}
              ${CAPS.has_regulators ? `<th class="sortable num" data-sort="n_reg">Reg Hits</th><th>Top Regulator</th>` : ""}
              ${CAPS.has_cell_identities ? `<th>Enriched Identity</th>` : ""}
              ${CAPS.has_cnmf_match ? `<th>cNMF Match</th>` : ""}
            </tr>
          </thead>
          <tbody>
            ${rows.map(p => {
              const top5 = p.top_genes.slice(0, 5).map(x => GENES.names[x[0]]).filter(Boolean).join(", ");
              const sigRegs = p.regs_primary.filter(r => r[2] != null && r[2] <= thresh);
              const topReg = p.regs_primary[0];
              const topRegStr = topReg && topReg[2] != null && topReg[2] <= thresh
                ? `<span class="mono">${esc(topReg[0])}</span> (${fmtSigned(topReg[1])})`
                : `<span class="muted">&mdash;</span>`;
              const cnmfTop = p.cnmf && p.cnmf[0] ? `${p.cnmf[0][1]} (r=${p.cnmf[0][2]})` : "&mdash;";
              return `
                <tr class="clickable dir-row" data-pidx="${p.idx}">
                  <td class="mono"><strong>${esc(p.name)}</strong></td>
                  <td>${stageBadge(p.stage)}</td>
                  <td>${esc(p.annotation)}</td>
                  ${CAPS.has_genes ? `<td class="mono" style="font-size:12px;">${esc(top5)}</td>` : ""}
                  ${CAPS.has_regulators ? `<td class="num">${sigRegs.length}</td><td>${topRegStr}</td>` : ""}
                  ${CAPS.has_cell_identities ? `<td style="font-size:12px;">${esc(p.dominant_state || "\u2014")}</td>` : ""}
                  ${CAPS.has_cnmf_match ? `<td class="mono" style="font-size:12px;">${esc(cnmfTop)}</td>` : ""}
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      `;

      dirEl.querySelectorAll("th.sortable").forEach(th => {
        th.addEventListener("click", () => {
          const col = th.dataset.sort;
          if (state.dirSort.col === col) state.dirSort.asc = !state.dirSort.asc;
          else { state.dirSort.col = col; state.dirSort.asc = col === "name" || col === "stage"; }
          renderDirectory();
        });
      });

      dirEl.querySelectorAll("tr.dir-row").forEach(tr => {
        tr.addEventListener("click", () => openProgram(Number(tr.dataset.pidx), "Overview"));
      });
    }

    // -----------------------------------------------------------------------
    // VIEW 2: PROGRAM EXPLORER
    // -----------------------------------------------------------------------
    function getFilteredPrograms() {
      const q = state.progQuery.trim().toLowerCase();
      const thresh = META.padj_thresh || 0.05;
      return PROGS.filter(p => {
        if (state.progFilter === "case" && p.stage !== "case") return false;
        if (state.progFilter === "baseline" && p.stage !== "baseline") return false;
        if (state.progFilter === "ora" && p.ora.length === 0) return false;
        if (state.progFilter === "reg" && !p.regs_primary.some(r => r[2] != null && r[2] <= thresh)) return false;
        if (!q) return true;
        const gStr = p.top_genes.slice(0, 15).map(x => GENES.names[x[0]] || "").join(" ").toLowerCase();
        const rStr = p.regs_primary.slice(0, 10).map(x => x[0]).join(" ").toLowerCase();
        return p.name.toLowerCase().includes(q) || p.annotation.toLowerCase().includes(q) || gStr.includes(q) || rStr.includes(q);
      });
    }

    function renderProgramFilters() {
      const filters = [{ id: "all", label: "All" }];
      if (META.n_case > 0) filters.push({ id: "case", label: "Case" });
      if (META.n_baseline > 0) filters.push({ id: "baseline", label: "Baseline" });
      if (CAPS.has_ora) filters.push({ id: "ora", label: "Has pathways" });
      if (CAPS.has_regulators) filters.push({ id: "reg", label: "Regulated" });

      const el = document.getElementById("prog-filters");
      el.innerHTML = filters.map(f =>
        `<button class="pill-btn ${state.progFilter === f.id ? "active" : ""}" data-pf="${f.id}">${esc(f.label)}</button>`
      ).join("");
      el.querySelectorAll(".pill-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          state.progFilter = btn.dataset.pf;
          renderProgramFilters();
          renderProgramList();
        });
      });
    }

    function renderProgramList() {
      const list = getFilteredPrograms();
      const thresh = META.padj_thresh || 0.05;
      const el = document.getElementById("prog-list");
      if (!list.length) {
        el.innerHTML = `<div class="empty-note">No matching programs.</div>`;
        return;
      }
      const item = p => {
        const sigCnt = p.regs_primary.filter(r => r[2] != null && r[2] <= thresh).length;
        const active = p.idx === state.progIdx;
        const meta = [];
        if (CAPS.has_regulators && sigCnt) meta.push(`${sigCnt} regulator${sigCnt === 1 ? "" : "s"}`);
        const nOra = p.n_ora_sig || p.ora.length;
        if (CAPS.has_ora && nOra) meta.push(`${nOra} pathway${nOra === 1 ? "" : "s"}`);
        return `
          <button class="list-item ${active ? "active" : ""}" role="option" aria-selected="${active}" data-pidx="${p.idx}">
            <div class="list-item-top"><span class="list-item-title">${esc(p.name)}</span></div>
            <div class="list-item-sub">${esc(annotationText(p))}</div>
            ${meta.length ? `<div class="list-item-meta">${meta.join(" &middot; ")}</div>` : ""}
          </button>
        `;
      };
      const groups = [["baseline", "Baseline"], ["case", "Case"]].map(([st, lbl]) => [lbl, list.filter(p => p.stage === st)]);
      const other = list.filter(p => p.stage !== "baseline" && p.stage !== "case");
      if (other.length) groups.push(["Programs", other]);
      const shown = groups.filter(([, arr]) => arr.length);
      el.innerHTML = shown.length > 1
        ? shown.map(([lbl, arr]) => `<div class="list-group-head" role="presentation"><span>${lbl}</span><span>${arr.length}</span></div>${arr.map(item).join("")}`).join("")
        : list.map(item).join("");

      el.querySelectorAll(".list-item").forEach(btn => {
        btn.addEventListener("click", () => {
          state.progIdx = Number(btn.dataset.pidx);
          renderProgramList();
          renderProgramDetail();
        });
      });
    }

    function renderProgramDetail() {
      const p = PROGS[state.progIdx];
      const container = document.getElementById("prog-detail");
      if (!p) { container.innerHTML = `<div class="empty-note">Select a program.</div>`; return; }

      const parts = [];
      const thresh = state.progRegPadj;
      const regsAll = (state.progRegSource === "secondary" && p.regs_secondary.length) ? p.regs_secondary : p.regs_primary;
      const regsFiltered = regsAll.filter(r => thresh === "all" ? true : (r[2] != null && r[2] <= thresh));

      // 1. Hero Card (calm macOS inspector header + quiet key-value strip)
      const topGeneName = p.top_genes.length ? GENES.names[p.top_genes[0][0]] : null;
      const topReg = p.regs_primary[0];
      const regCut = META.padj_thresh || 0.05;
      const metaItems = [];
      if (topGeneName) {
        metaItems.push(`<div class="prog-meta-item"><span class="prog-meta-label">Top gene</span><span class="prog-meta-val"><button class="link-btn prog-gene-link" type="button" data-gene="${esc(topGeneName)}">${esc(topGeneName)}</button></span></div>`);
      }
      if (topReg && topReg[2] != null && topReg[2] <= regCut) {
        const regInG = GENES.names && GENES.names.includes(topReg[0]);
        const regEl = regInG
          ? `<button class="link-btn prog-reg-gene" type="button" data-gene="${esc(topReg[0])}">${esc(topReg[0])}</button>`
          : `<span class="mono"><strong>${esc(topReg[0])}</strong></span>`;
        metaItems.push(`<div class="prog-meta-item"><span class="prog-meta-label">Top regulator</span><span class="prog-meta-val">${regEl} ${fmtSigned(topReg[1])}</span></div>`);
      }
      if (p.dominant_state) {
        metaItems.push(`<div class="prog-meta-item"><span class="prog-meta-label">Dominant state</span><span class="prog-meta-val">${esc(p.dominant_state)}</span></div>`);
      }
      if (p.disease_de && p.disease_de.length) {
        const disText = p.disease_de.slice(0, 2).map(d => `<span class="mono">${esc(d[2])}</span> <span class="muted">(${fmtSci(d[4])})</span>`).join(", ");
        metaItems.push(`<div class="prog-meta-item"><span class="prog-meta-label">Disease overlap</span><span class="prog-meta-val">${disText}</span></div>`);
      }
      if (p.cnmf && p.cnmf.length) {
        metaItems.push(`<div class="prog-meta-item"><span class="prog-meta-label">cNMF match</span><span class="prog-meta-val"><span class="mono">${esc(p.cnmf[0][1])}</span> <span class="muted">(r = ${p.cnmf[0][2]})</span></span></div>`);
      }
      if (p.related && p.related.length) {
        const relText = p.related.map(([oidx, cr]) =>
          `<button class="link-btn prog-rel-btn" type="button" data-pidx="${oidx}">${esc(PROGS[oidx].name)}</button> <span class="muted">(${cr})</span>`
        ).join(", ");
        metaItems.push(`<div class="prog-meta-item"><span class="prog-meta-label">Related programs</span><span class="prog-meta-val">${relText}</span></div>`);
      }

      parts.push(`
        <div class="card">
          <div class="hero-top">
            <div>
              <h1 class="hero-title">${esc(p.name)} ${stageBadge(p.stage)}</h1>
              <p class="hero-sub">${esc(annotationText(p))}</p>
            </div>
          </div>
          ${metaItems.length ? `<div class="prog-meta-strip">${metaItems.join("")}</div>` : ""}
        </div>
      `);

      // 2. Program Genes Card (crisp 2-column table, zero redundant bars)
      if (CAPS.has_genes && p.top_genes.length) {
        const showN = Math.min(state.progTopGenesN, p.top_genes.length);
        const sliceGenes = p.top_genes.slice(0, showN);
        const showTau = sliceGenes.some(([gIdx]) => GENES.tau && GENES.tau[gIdx] != null);
        // Hide the DE column when none of the shown genes is significant (it would be all dashes)
        const showDe = CAPS.has_gene_de && sliceGenes.some(([gIdx]) => GENES.global_de[gIdx] && GENES.global_de[gIdx][2] <= 0.05);
        const nOpts = [16, 30, 50, 100].filter(n => n <= Math.max(p.top_genes.length, 16));
        const renderGeneTbl = rowsSubset => `
          <div class="table-wrap">
            <table class="data-tbl">
              <thead>
                <tr>
                  <th class="num">#</th>
                  <th>Gene</th>
                  <th class="num">${CAPS.has_w_weights ? "Weight (W)" : "Rank"}</th>
                  ${showTau ? `<th class="num">&tau;</th>` : ""}
                  ${showDe ? `<th class="num">Perturb DE</th>` : ""}
                </tr>
              </thead>
              <tbody>
                ${rowsSubset.map(([gIdx, wVal, rk]) => {
                  const gName = GENES.names[gIdx];
                  const tauVal = (GENES.tau && GENES.tau[gIdx] != null) ? GENES.tau[gIdx].toFixed(2) : "&mdash;";
                  const de = (showDe && GENES.global_de[gIdx]) ? GENES.global_de[gIdx] : null;
                  const deCell = (de && de[2] <= 0.05) ? fmtSigned(de[0]) : `<span class="muted">&mdash;</span>`;
                  return `
                    <tr class="clickable prog-gene-row" data-gidx="${gIdx}">
                      <td class="num muted">${rk}</td>
                      <td><button class="link-btn" type="button">${esc(gName)}</button></td>
                      <td class="num mono">${wVal != null ? wVal.toFixed(2) : "#" + rk}</td>
                      ${showTau ? `<td class="num mono">${tauVal}</td>` : ""}
                      ${showDe ? `<td class="num mono">${deCell}</td>` : ""}
                    </tr>
                  `;
                }).join("")}
              </tbody>
            </table>
          </div>
        `;
        const useSingle = sliceGenes.length <= 8;
        const mid = Math.ceil(sliceGenes.length / 2);
        const geneTablesHtml = useSingle
          ? renderGeneTbl(sliceGenes)
          : renderGeneTbl(sliceGenes.slice(0, mid)) + renderGeneTbl(sliceGenes.slice(mid));

        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Top Genes</h2>
                <p class="card-sub">Ranked by ${CAPS.has_w_weights ? "W loading" : "rank"}${showTau ? "; &tau; = specificity (1 = unique to one program)" : ""}. Select a gene to open it.</p>
              </div>
              <div class="subtabs" id="prog-gene-n-tabs">
                ${nOpts.map(n =>
                  `<button class="subtab ${state.progTopGenesN === n ? "active" : ""}" data-gn="${n}">${n}</button>`
                ).join("")}
              </div>
            </div>
            <div class="prog-gene-tables${useSingle ? " single-col" : ""}">
              ${geneTablesHtml}
            </div>
          </div>
        `);
      }

      // 3. Cell Types & Identities Card
      if (CAPS.has_cell_identities && Object.keys(p.cell_identities || {}).length > 0) {
        const dims = (DATA.identity_dims || []).filter(d => p.cell_identities[d]);
        if (!dims.includes(state.progDim)) state.progDim = dims[0];
        const dimObj = p.cell_identities[state.progDim] || { pool_note: "", rows: [] };
        const rows = dimObj.rows || [];

        const compTop = rows.map((r, i) =>
          `<div class="comp-seg" title="${esc(r[0])}: ${r[3]}% of top cells" style="width:${r[3]}%;background:${CHART_COLORS[i % CHART_COLORS.length]};"></div>`
        ).join("");
        const compPool = rows.map((r, i) =>
          `<div class="comp-seg" title="${esc(r[0])}: ${r[2]}% of pool" style="width:${r[2]}%;background:${CHART_COLORS[i % CHART_COLORS.length]};"></div>`
        ).join("");
        const legend = rows.map((r, i) =>
          `<span><span class="legend-dot" style="background:${CHART_COLORS[i % CHART_COLORS.length]};"></span>${esc(r[0])}</span>`
        ).join("");

        const qcHtml = (CAPS.has_qc_correlates && p.qc_correlates && p.qc_correlates.length) ? `
          <div class="prog-inline-footer">
            <strong>QC correlates</strong>
            ${p.qc_correlates.map(([lbl, rVal]) => {
              const cls = Math.abs(rVal) >= 0.15 ? (rVal >= 0 ? "sig-up" : "sig-down") : "";
              return `<span>${esc(lbl)}: <span class="mono ${cls}">${rVal >= 0 ? "+" : ""}${rVal.toFixed(3)}</span></span>`;
            }).join("")}
          </div>
        ` : "";

        const compHtml = `
          <div class="comp-wrap">
            <div class="comp-row">
              <div class="comp-label">Top 10% cells</div>
              <div class="comp-bar">${compTop}</div>
            </div>
            <div class="comp-row">
              <div class="comp-label">All cells</div>
              <div class="comp-bar">${compPool}</div>
            </div>
            <div class="legend-row">${legend}</div>
          </div>
        `;

        const idTableHtml = `
          <div class="table-wrap">
            <table class="data-tbl">
              <thead>
                <tr>
                  <th>Group</th>
                  <th class="num">Cells</th>
                  <th class="num">In top 10%</th>
                  <th class="num">Of all cells</th>
                  <th class="num">Enrichment</th>
                  <th class="num" title="Share of cells with nonzero usage">Active</th>
                </tr>
              </thead>
              <tbody>
                ${rows.map(r => {
                  const enrCls = r[4] >= 1.5 ? "sig-up" : (r[4] <= 0.67 ? "sig-down" : "");
                  return `
                    <tr title="Mean usage ${r[5].toFixed(4)}">
                      <td>${esc(r[0])}</td>
                      <td class="num">${r[1].toLocaleString()}</td>
                      <td class="num">${r[3].toFixed(1)}%</td>
                      <td class="num">${r[2].toFixed(1)}%</td>
                      <td class="num"><strong class="${enrCls}">${r[4].toFixed(2)}&times;</strong></td>
                      <td class="num">${r[6].toFixed(0)}%</td>
                    </tr>
                  `;
                }).join("")}
              </tbody>
            </table>
          </div>
        `;

        const idBodyHtml = CAPS.has_embed_usage ? `
          <div class="prog-id-split">
            <div class="prog-id-left">
              <div class="canvas-wrap"><canvas id="prog-usage-canvas"></canvas></div>
              <div class="muted" style="font-size:12px;">${esc(DATA.embedding.primary_name)} colored by ${esc(p.name)} usage (H)</div>
            </div>
            <div class="prog-id-right">
              ${compHtml}
            </div>
          </div>
          <div style="margin-top:14px;">${idTableHtml}</div>
        ` : `${compHtml}<div style="margin-top:10px;">${idTableHtml}</div>`;

        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Where It Is Active</h2>
                <p class="card-sub">${esc(dimObj.pool_note)}</p>
              </div>
              <div class="subtabs" id="prog-dim-tabs">
                ${dims.map(d =>
                  `<button class="subtab ${state.progDim === d ? "active" : ""}" data-dim="${esc(d)}">${esc(d)}</button>`
                ).join("")}
              </div>
            </div>
            ${idBodyHtml}
            ${qcHtml}
          </div>
        `);
      }

      // 4. Upstream Regulators Card (Clean Table | Volcano switch, zero redundant bars)
      if (CAPS.has_regulators || CAPS.has_hweight) {
        if (state.progRegView !== "table" && state.progRegView !== "volcano") state.progRegView = "table";
        let regBodyHtml = "";
        if (state.progRegView === "volcano") {
          const vPts = regsAll.filter(r => r[1] != null && r[2] != null).map(r => ({
            tgt: r[0],
            x: r[1],
            y: Math.min(25, -Math.log10(Math.max(r[2], 1e-25))),
            padj: r[2],
          }));
          if (vPts.length) {
            const W = 760, H = 250, padL = 48, padR = 20, padT = 16, padB = 34;
            const bound = Math.max(...vPts.map(pt => Math.abs(pt.x)), 0.25);
            const maxY = Math.max(...vPts.map(pt => pt.y), 2.0);
            const sx = x => padL + ((x + bound) / (2 * bound)) * (W - padL - padR);
            const sy = y => H - padB - (y / maxY) * (H - padT - padB);
            const cutY = thresh === "all" ? null : -Math.log10(thresh);
            const topLbls = vPts.slice().sort((a, b) => b.y - a.y).slice(0, 8);
            regBodyHtml = `
              <div class="svg-box">
                <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Program regulator volcano plot">
                  <line x1="${sx(0).toFixed(1)}" y1="${padT}" x2="${sx(0).toFixed(1)}" y2="${H - padB}" stroke="var(--border-strong)" stroke-dasharray="3,3" />
                  ${cutY != null && cutY <= maxY ? `<line x1="${padL}" y1="${sy(cutY).toFixed(1)}" x2="${W - padR}" y2="${sy(cutY).toFixed(1)}" stroke="var(--border-strong)" stroke-dasharray="3,3" />` : ""}
                  <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
                  <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
                  ${vPts.map(pt => {
                    const isSig = thresh === "all" ? true : pt.padj <= thresh;
                    const col = isSig ? (pt.x >= 0 ? "var(--signal-up)" : "var(--signal-down)") : "var(--text-tertiary)";
                    const inGenes = GENES.names && GENES.names.includes(pt.tgt);
                    const tip = `<b>${esc(pt.tgt)}</b><br/>logFC: ${pt.x >= 0 ? "+" : ""}${pt.x.toFixed(3)}<br/>padj: ${pt.padj.toExponential(2)}`;
                    return `<circle class="${inGenes ? "prog-reg-gene" : ""}" ${inGenes ? `data-gene="${esc(pt.tgt)}"` : ""} cx="${sx(pt.x).toFixed(1)}" cy="${sy(pt.y).toFixed(1)}" r="${isSig ? 5.2 : 3.5}" fill="${col}" fill-opacity="${isSig ? 0.9 : 0.45}" data-tip="${esc(tip)}" style="cursor:${inGenes ? "pointer" : "default"};" />`;
                  }).join("")}
                  ${topLbls.filter(pt => pt.y >= 1.0).map(pt =>
                    `<text x="${Math.min(sx(pt.x) + 7, W - 75).toFixed(1)}" y="${Math.max(sy(pt.y) - 4, 14).toFixed(1)}" fill="var(--text-primary)" font-size="12" font-weight="600" font-family="var(--font-mono)">${esc(pt.tgt)}</text>`
                  ).join("")}
                  <text x="${(W / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--text-secondary)" font-size="12">Effect / logFC</text>
                  <text x="14" y="${(H / 2).toFixed(1)}" text-anchor="middle" fill="var(--text-secondary)" font-size="12" transform="rotate(-90 14 ${(H / 2).toFixed(1)})">&minus;log10(padj)</text>
                </svg>
              </div>
            `;
          } else {
            regBodyHtml = `<div class="empty-note">No regulator coordinates available for volcano plot.</div>`;
          }
        } else {
          regBodyHtml = regsFiltered.length ? `
            <div class="table-wrap prog-table-scroll">
              <table class="data-tbl">
                <thead>
                  <tr>
                    <th>Target</th>
                    <th class="num">Effect / logFC</th>
                    <th class="num">padj</th>
                    <th class="num">Cells</th>
                    ${CAPS.has_reg_guides ? `<th class="num">Guides</th>` : ""}
                    ${CAPS.has_reg_t ? `<th class="num">t</th>` : ""}
                  </tr>
                </thead>
                <tbody>
                  ${regsFiltered.slice(0, 40).map(r => {
                    const [tgt, lfc, padj, nc, ng, tv] = r;
                    const inGenes = GENES.names && GENES.names.includes(tgt);
                    return `
                      <tr>
                        <td class="mono">${inGenes ? `<button class="link-btn prog-reg-gene" type="button" data-gene="${esc(tgt)}">${esc(tgt)}</button>` : esc(tgt)}</td>
                        <td class="num">${fmtSigned(lfc)}</td>
                        <td class="num mono">${fmtSci(padj)}</td>
                        <td class="num">${nc != null ? nc.toLocaleString() : "&mdash;"}</td>
                        ${CAPS.has_reg_guides ? `<td class="num">${ng != null ? ng : "&mdash;"}</td>` : ""}
                        ${CAPS.has_reg_t ? `<td class="num mono">${tv != null ? tv.toFixed(1) : "&mdash;"}</td>` : ""}
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          ` : `<div class="empty-note">No perturbation reaches padj &le; ${thresh}. Raise the padj cutoff to see weaker effects.</div>`;
        }

        const hwHtml = (CAPS.has_hweight && p.hweight_regs && p.hweight_regs.length) ? `
          <div class="prog-inline-footer">
            <strong>H-weight regulators</strong>
            <span class="gene-inline-list">${p.hweight_regs.map(h =>
              GENES.names && GENES.names.includes(h)
                ? `<button class="gene-inline-link prog-gene-link" type="button" data-gene="${esc(h)}">${esc(h)}</button>`
                : esc(h)
            ).join(", ")}</span>
          </div>
        ` : "";

        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Regulators</h2>
                <p class="card-sub">Perturbations that shift this program's usage &middot; ${regsFiltered.length} pass${regsFiltered.length === 1 ? "es" : ""} the cutoff</p>
              </div>
              <div class="ctrl-row">
                ${CAPS.has_secondary_regulators ? `
                  <label>Test
                    <select class="select" id="prog-reg-src" aria-label="Regulator test">
                      <option value="primary" ${state.progRegSource === "primary" ? "selected" : ""}>${esc(META.primary_reg_label)}</option>
                      <option value="secondary" ${state.progRegSource === "secondary" ? "selected" : ""}>${esc(META.secondary_reg_label)}</option>
                    </select>
                  </label>
                ` : ""}
                <label>padj
                  <select class="select" id="prog-reg-padj" aria-label="Adjusted p-value cutoff">
                    ${[0.01, 0.05, 0.1, "all"].map(v =>
                      `<option value="${v}" ${state.progRegPadj === v ? "selected" : ""}>${v === "all" ? "Any" : "\u2264 " + v}</option>`
                    ).join("")}
                  </select>
                </label>
                <div class="subtabs" id="prog-reg-view">
                  <button class="subtab ${state.progRegView === "table" ? "active" : ""}" data-rv="table">Table</button>
                  <button class="subtab ${state.progRegView === "volcano" ? "active" : ""}" data-rv="volcano">Volcano</button>
                </div>
              </div>
            </div>
            ${regBodyHtml}
            ${hwHtml}
          </div>
        `);
      }

      // 5. Pathway & Signature Profile Card (Clean Table | Plot for ORA + inline gene links)
      if (CAPS.has_ora || CAPS.has_gsea || CAPS.has_disease_de) {
        const availPtabs = [];
        if (CAPS.has_ora) availPtabs.push(["ora", `ORA (${p.n_ora_sig || p.ora.length})`]);
        if (CAPS.has_gsea) availPtabs.push(["gsea", `GSEA (${p.gsea.length})`]);
        if (CAPS.has_disease_de) availPtabs.push(["disease", `Disease (${p.disease_de.length})`]);
        if (!availPtabs.some(x => x[0] === state.progPathwayTab)) state.progPathwayTab = availPtabs[0][0];

        const renderInlineGenes = gArr => {
          const list = (gArr || []).slice(0, 10);
          if (!list.length) return `<span class="muted">&mdash;</span>`;
          return `<div class="gene-inline-list">${list.map(g =>
            GENES.names && GENES.names.includes(g)
              ? `<button class="gene-inline-link prog-gene-link" type="button" data-gene="${esc(g)}">${esc(g)}</button>`
              : esc(g)
          ).join(", ")}</div>`;
        };

        let pBody = "";
        if (state.progPathwayTab === "ora") {
          if (state.progOraView === "plot" && p.ora.length) {
            const topOra = p.ora.slice(0, 12);
            const maxNl = Math.max(...topOra.map(o => Math.min(20, -Math.log10(Math.max(o[3] || 1, 1e-20)))), 2);
            const W = 860, rowH = 22, padL = 290, padR = 24, padT = 8, padB = 24;
            const H = padT + topOra.length * rowH + padB;
            const sx = nl => padL + (nl / maxNl) * (W - padL - padR);
            pBody = `
              <div class="svg-box">
                <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="ORA pathway enrichment dot plot">
                  <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
                  ${topOra.map((o, i) => {
                    const y = padT + i * rowH + rowH / 2;
                    const nl = Math.min(20, -Math.log10(Math.max(o[3] || 1, 1e-20)));
                    const x = sx(nl);
                    const ovCnt = parseInt(String(o[2]).split("/")[0], 10) || (o[5] ? o[5].length : 4);
                    const rad = Math.max(3.5, Math.min(8, 2.8 + Math.sqrt(ovCnt) * 0.85));
                    const lbl = o[0].length > 42 ? o[0].slice(0, 41) + "\u2026" : o[0];
                    const tip = `<b>${esc(o[0])}</b><br/>padj: ${fmtSci(o[3])}<br/>Overlap: ${esc(o[2])}${o[4] != null ? `<br/>Odds: ${o[4].toFixed(1)}` : ""}`;
                    return `
                      <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--text-primary)" font-size="12">${esc(lbl)}</text>
                      <line x1="${padL}" y1="${y}" x2="${x.toFixed(1)}" y2="${y}" stroke="var(--border-strong)" stroke-width="1.5" />
                      <circle cx="${x.toFixed(1)}" cy="${y}" r="${rad.toFixed(1)}" fill="var(--accent-teal)" data-tip="${esc(tip)}" />
                    `;
                  }).join("")}
                  <text x="${((padL + W - padR) / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="var(--text-secondary)" font-size="12">&minus;log10(padj)</text>
                </svg>
              </div>
            `;
          } else {
            const multiLib = new Set(p.ora.map(o => o[1])).size > 1;
            pBody = p.ora.length ? `
              <div class="table-wrap prog-table-scroll">
                <table class="data-tbl">
                  <thead><tr><th>Term</th>${multiLib ? "<th>Library</th>" : ""}<th class="num">Overlap</th><th class="num">padj</th><th class="num">Odds</th><th>Genes</th></tr></thead>
                  <tbody>
                    ${p.ora.map(o => `
                      <tr>
                        <td>${esc(o[0].replace(/\s*\((GO:\d+)\)\s*$/, ""))}${/\(GO:\d+\)/.test(o[0]) ? ` <span class="muted mono" style="font-size:12px;">${esc((o[0].match(/GO:\d+/) || [""])[0])}</span>` : ""}</td>
                        ${multiLib ? `<td class="muted">${esc(o[1])}</td>` : ""}
                        <td class="num mono">${esc(o[2])}</td>
                        <td class="num mono">${fmtSci(o[3])}</td>
                        <td class="num">${o[4] != null ? o[4].toFixed(1) : "&mdash;"}</td>
                        <td>${renderInlineGenes(o[5])}</td>
                      </tr>
                    `).join("")}
                  </tbody>
                </table>
              </div>
            ` : `<div class="empty-note">No pathway reaches padj &le; ${META.padj_thresh || 0.05} for this program.</div>`;
          }
        } else if (state.progPathwayTab === "gsea") {
          pBody = p.gsea.length ? `
            <div class="table-wrap prog-table-scroll">
              <table class="data-tbl">
                <thead><tr><th>Term</th><th class="num">NES</th><th class="num">FDR q-val</th><th class="num">Tag %</th><th>Leading Edge Genes</th></tr></thead>
                <tbody>
                  ${p.gsea.map(g => `
                    <tr>
                      <td><strong>${esc(g[0])}</strong></td>
                      <td class="num">${fmtSigned(g[1])}</td>
                      <td class="num mono">${fmtSci(g[2])}</td>
                      <td class="num mono">${esc(g[3])}</td>
                      <td>${renderInlineGenes(g[4])}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          ` : `<div class="empty-note">No GSEA terms at FDR &le; 0.25 for this program.</div>`;
        } else {
          pBody = p.disease_de.length ? `
            <div class="table-wrap">
              <table class="data-tbl">
                <thead><tr><th>Source</th><th>Method</th><th>Signature</th><th class="num">Score (NES / Odds)</th><th class="num">padj / FDR</th></tr></thead>
                <tbody>
                  ${p.disease_de.map(d => `
                    <tr>
                      <td>${esc(d[0])}</td>
                      <td class="muted">${esc(d[1])}</td>
                      <td class="mono"><strong>${esc(d[2])}</strong></td>
                      <td class="num mono">${d[3] != null ? d[3].toFixed(2) : "&mdash;"}</td>
                      <td class="num mono">${fmtSci(d[4])}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          ` : `<div class="empty-note">No significant disease DE signature overlap for this program.</div>`;
        }

        const oraToggleHtml = (state.progPathwayTab === "ora" && p.ora.length > 0) ? `
          <div class="subtabs" id="prog-ora-view">
            <button class="subtab ${state.progOraView !== "plot" ? "active" : ""}" data-ov="table">Table</button>
            <button class="subtab ${state.progOraView === "plot" ? "active" : ""}" data-ov="plot">Dot Plot</button>
          </div>
        ` : "";

        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Pathways &amp; Signatures</h2>
                <p class="card-sub">${state.progPathwayTab === "ora" && p.ora.length ? `${esc(p.ora[0][1])} &middot; ${p.n_ora_sig > p.ora.length ? `top ${p.ora.length} of ${p.n_ora_sig} significant terms` : "significant terms only"}` : "Gene-set enrichment of this program"}</p>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
                ${oraToggleHtml}
                <div class="subtabs" id="prog-pathway-tabs">
                  ${availPtabs.map(([id, lbl]) =>
                    `<button class="subtab ${state.progPathwayTab === id ? "active" : ""}" data-ptab="${id}">${esc(lbl)}</button>`
                  ).join("")}
                </div>
              </div>
            </div>
            ${pBody}
          </div>
        `);
      }

      container.innerHTML = parts.join("");

      const progCanvas = document.getElementById("prog-usage-canvas");
      if (progCanvas) drawEmbeddingCanvas(progCanvas, "usage", "primary", p.idx, 195);
      bindSvgTips(container);

      // Attach listeners
      container.querySelectorAll(".prog-rel-btn").forEach(b =>
        b.addEventListener("click", () => openProgram(Number(b.dataset.pidx), p.name))
      );
      container.querySelectorAll(".prog-gene-row").forEach(b =>
        b.addEventListener("click", () => openGeneByIdx(Number(b.dataset.gidx), p.name))
      );
      container.querySelectorAll(".prog-gene-link, .prog-reg-gene").forEach(b =>
        b.addEventListener("click", () => openGeneByName(b.dataset.gene, p.name))
      );
      const gnTabs = container.querySelector("#prog-gene-n-tabs");
      if (gnTabs) gnTabs.querySelectorAll(".subtab").forEach(b =>
        b.addEventListener("click", () => { state.progTopGenesN = Number(b.dataset.gn); renderProgramDetail(); })
      );
      const dimTabs = container.querySelector("#prog-dim-tabs");
      if (dimTabs) dimTabs.querySelectorAll(".subtab").forEach(b =>
        b.addEventListener("click", () => { state.progDim = b.dataset.dim; renderProgramDetail(); })
      );
      const srcSel = container.querySelector("#prog-reg-src");
      if (srcSel) srcSel.addEventListener("change", e => { state.progRegSource = e.target.value; renderProgramDetail(); });
      const rvTabs = container.querySelector("#prog-reg-view");
      if (rvTabs) rvTabs.querySelectorAll(".subtab").forEach(b =>
        b.addEventListener("click", () => { state.progRegView = b.dataset.rv; renderProgramDetail(); })
      );
      const padjSel = container.querySelector("#prog-reg-padj");
      if (padjSel) padjSel.addEventListener("change", e => {
        state.progRegPadj = e.target.value === "all" ? "all" : Number(e.target.value);
        renderProgramDetail();
      });
      const ptabs = container.querySelector("#prog-pathway-tabs");
      if (ptabs) ptabs.querySelectorAll(".subtab").forEach(b =>
        b.addEventListener("click", () => { state.progPathwayTab = b.dataset.ptab; renderProgramDetail(); })
      );
      const ovTabs = container.querySelector("#prog-ora-view");
      if (ovTabs) ovTabs.querySelectorAll(".subtab").forEach(b =>
        b.addEventListener("click", () => { state.progOraView = b.dataset.ov; renderProgramDetail(); })
      );
    }

    // -----------------------------------------------------------------------
    // VIEW 3: GENE EXPLORER
    // -----------------------------------------------------------------------
    function renderGeneControls() {
      const filters = [
        { id: "priority", label: "Featured" },
        { id: "all", label: "All" },
      ];
      if (CAPS.has_per_target_de) filters.push({ id: "targets", label: "Perturbed" });
      if (CAPS.has_gene_de) filters.push({ id: "de_sig", label: "DE significant" });
      if (CAPS.has_w_weights) {
        filters.push({ id: "spec", label: "Specific" });
        filters.push({ id: "broad", label: "Shared" });
      }
      const fEl = document.getElementById("gene-filters");
      fEl.innerHTML = filters.map(f =>
        `<button class="pill-btn ${state.geneFilter === f.id ? "active" : ""}" data-gf="${f.id}">${esc(f.label)}</button>`
      ).join("");
      fEl.querySelectorAll(".pill-btn").forEach(b =>
        b.addEventListener("click", () => {
          state.geneFilter = b.dataset.gf;
          state.geneLimit = 150;
          renderGeneControls();
          renderGeneList();
        })
      );

      const sorts = [];
      if (CAPS.has_w_weights) sorts.push(["max_w", "Sort: Max Program Loading"]);
      if (CAPS.has_gene_de) {
        sorts.push(["de_lfc", "Sort: Perturbation |log2FC|"]);
        sorts.push(["de_padj", "Sort: Perturbation DE padj"]);
      }
      if (CAPS.has_w_weights) sorts.push(["tau", "Sort: Specificity (\u03c4)"]);
      sorts.push(["n_top50", "Sort: # Programs Top-50"]);
      sorts.push(["alpha", "Sort: Alphabetical"]);

      const sEl = document.getElementById("gene-sort");
      sEl.innerHTML = sorts.map(([v, l]) =>
        `<option value="${v}" ${state.geneSort === v ? "selected" : ""}>${esc(l)}</option>`
      ).join("");
    }

    function getFilteredGeneIndices() {
      const names = GENES.names || [];
      const q = state.geneQuery.trim().toLowerCase();
      const prioMap = GENES.priority_map || {};
      const out = [];

      for (let i = 0; i < names.length; i++) {
        if (q && !names[i].toLowerCase().includes(q)) continue;
        if (!q) {
          if (state.geneFilter === "priority" && prioMap[i] === undefined) continue;
          if (state.geneFilter === "targets" && !(GENES.target_self && GENES.target_self[names[i]])) continue;
          if (state.geneFilter === "de_sig") {
            const de = GENES.global_de && GENES.global_de[i];
            if (!de || de[2] > 0.05) continue;
          }
          if (state.geneFilter === "spec") {
            if (!GENES.tau || GENES.tau[i] == null || GENES.tau[i] < 0.85) continue;
          }
          if (state.geneFilter === "broad") {
            if (!GENES.n_top50 || GENES.n_top50[i] < 2) continue;
          }
        }
        out.push(i);
      }

      const sortKey = state.geneSort;
      out.sort((a, b) => {
        if (q) {
          const ae = names[a].toLowerCase() === q ? 0 : (names[a].toLowerCase().startsWith(q) ? 1 : 2);
          const be = names[b].toLowerCase() === q ? 0 : (names[b].toLowerCase().startsWith(q) ? 1 : 2);
          if (ae !== be) return ae - be;
        }
        if (sortKey === "max_w") return (GENES.max_w[b] || 0) - (GENES.max_w[a] || 0);
        if (sortKey === "tau") return (GENES.tau[b] || 0) - (GENES.tau[a] || 0);
        if (sortKey === "n_top50") return (GENES.n_top50[b] || 0) - (GENES.n_top50[a] || 0);
        if (sortKey === "de_lfc") {
          const va = GENES.global_de[a] ? Math.abs(GENES.global_de[a][0]) : -1;
          const vb = GENES.global_de[b] ? Math.abs(GENES.global_de[b][0]) : -1;
          return vb - va;
        }
        if (sortKey === "de_padj") {
          const va = GENES.global_de[a] ? GENES.global_de[a][1] : -1;
          const vb = GENES.global_de[b] ? GENES.global_de[b][1] : -1;
          return vb - va;
        }
        return names[a].localeCompare(names[b]);
      });
      return out;
    }

    function renderGeneList() {
      if (!CAPS.has_genes) return;
      const matches = getFilteredGeneIndices();
      const el = document.getElementById("gene-list");
      if (!matches.length) {
        el.innerHTML = `<div class="empty-note">No matching genes.</div>`;
        return;
      }
      const sliced = matches.slice(0, state.geneLimit);
      el.innerHTML = sliced.map(gi => {
        const gName = GENES.names[gi];
        const prim = PROGS[GENES.primary_prog[gi]];
        const active = gi === state.geneIdx;
        const wStr = CAPS.has_w_weights && GENES.max_w[gi] != null ? `W ${GENES.max_w[gi].toFixed(1)}` : `top-50 in ${GENES.n_top50[gi]}`;
        const de = CAPS.has_gene_de && GENES.global_de[gi] ? GENES.global_de[gi] : null;
        const deStr = de && de[2] <= 0.05 ? ` &middot; ${fmtSigned(de[0])}` : "";
        return `
          <button class="list-item ${active ? "active" : ""}" role="option" aria-selected="${active}" data-gidx="${gi}">
            <div class="list-item-top"><span class="list-item-title">${esc(gName)}</span></div>
            <div class="list-item-meta">${esc(prim ? prim.name : "")} &middot; ${wStr}${deStr}</div>
          </button>
        `;
      }).join("") + (matches.length > sliced.length ? `
        <button class="pill-btn" id="gene-load-more" style="margin:8px auto;">
          Showing ${sliced.length} of ${matches.length.toLocaleString()} &mdash; Show 150 more
        </button>
      ` : "");

      el.querySelectorAll(".list-item").forEach(b =>
        b.addEventListener("click", () => {
          state.geneIdx = Number(b.dataset.gidx);
          renderGeneList();
          renderGeneDetail();
        })
      );
      const moreBtn = el.querySelector("#gene-load-more");
      if (moreBtn) moreBtn.addEventListener("click", () => { state.geneLimit += 150; renderGeneList(); });
    }

    function renderGeneDetail() {
      if (!CAPS.has_genes) return;
      const gi = state.geneIdx;
      const gName = GENES.names[gi];
      const container = document.getElementById("gene-detail");
      if (!gName) { container.innerHTML = `<div class="empty-note">Select a gene.</div>`; return; }

      const parts = [];
      const prioIdx = (GENES.priority_map || {})[gi];
      const primProg = PROGS[GENES.primary_prog[gi]];
      const tau = CAPS.has_w_weights && GENES.tau[gi] != null ? GENES.tau[gi] : null;
      const caseFrac = GENES.case_frac && GENES.case_frac[gi] != null ? GENES.case_frac[gi] : null;
      const kdSelf = (GENES.target_self || {})[gName];

      // 1. Gene Hero Card
      const tauLabel = tau == null ? "" : (tau >= 0.85 ? "Program Specialist" : (tau >= 0.60 ? "Moderate Specificity" : "Broadly Shared"));
      const kdBadge = kdSelf
        ? `<span class="badge badge-accent">CRISPRi Target (${kdSelf.n_cells} cells): on-target ${fmtSigned(kdSelf.logFC)}, padj ${fmtSci(kdSelf.padj)}</span>`
        : "";
      const splitBar = caseFrac != null ? `
        <div style="margin-top:12px;">
          <div class="group-label" style="margin:0 0 4px;">Share of total loading</div>
          <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--text-secondary);margin-bottom:4px;">
            <span>Case programs ${(caseFrac * 100).toFixed(0)}%</span>
            <span>Baseline programs ${((1 - caseFrac) * 100).toFixed(0)}%</span>
          </div>
          <div class="comp-bar" style="height:10px;">
            <div class="comp-seg" style="width:${(caseFrac * 100).toFixed(1)}%;background:var(--case-fg);"></div>
            <div class="comp-seg" style="width:${((1 - caseFrac) * 100).toFixed(1)}%;background:var(--text-tertiary);"></div>
          </div>
        </div>
      ` : "";

      parts.push(`
        <div class="card">
          <div class="hero-top">
            <div>
              <h1 class="hero-title"><span class="mono">${esc(gName)}</span> ${kdBadge}</h1>
              <p class="hero-sub">
                Primary program:
                ${primProg ? `<button class="link-btn gene-prog-link" data-pidx="${primProg.idx}">${esc(primProg.name)}</button>${primProg.annotation && primProg.annotation !== "\u2014" ? ` &middot; ${esc(primProg.annotation)}` : ""}` : "&mdash;"}
              </p>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:6px;">
              ${tau != null ? `<span class="badge badge-accent" title="Specificity &tau;: 1 = loads on one program only">${tauLabel} &middot; &tau; ${tau.toFixed(2)}</span>` : ""}
              <span class="badge" title="Programs where this gene ranks in the top 50 / top 300">Top 50 in ${GENES.n_top50[gi]} &middot; Top 300 in ${GENES.n_top300[gi]}</span>
            </div>
          </div>
          ${splitBar}
        </div>
      `);

      // 2. Program Prevalence Card
      const topProgs = GENES.top_progs[gi] || [];
      if (topProgs.length) {
        const maxPw = CAPS.has_w_weights ? Math.max(...topProgs.map(x => x[1] || 0), 1e-6) : 1;
        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Programs</h2>
                <p class="card-sub">Where ${esc(gName)} loads most strongly (W &middot; rank within program). Select one to open it.</p>
              </div>
            </div>
            <div>
              ${topProgs.map(([pIdx, wVal, rk]) => {
                const pr = PROGS[pIdx];
                const pctW = CAPS.has_w_weights ? (100 * (wVal || 0) / maxPw) : Math.max(10, 100 - Math.min(rk, 300) * 0.3);
                return `
                  <div class="prev-row gene-prog-row" role="button" tabindex="0" data-pidx="${pIdx}">
                    <span class="prev-name">${esc(pr.name)}</span>
                    <span class="prev-ann" title="${esc(annotationText(pr))}">${esc(annotationText(pr))}</span>
                    <span class="bar-track"><span class="bar-fill" style="display:block;width:${pctW.toFixed(1)}%"></span></span>
                    <span class="bar-val">${wVal != null ? wVal.toFixed(2) + " &middot; " : ""}#${rk}</span>
                  </div>
                `;
              }).join("")}
            </div>
          </div>
        `);
      }

      // 3. Original-Data DE Card
      if (CAPS.has_gene_de && GENES.global_de[gi]) {
        const [lfc, nl10, padj, pctPert, pctCtrl, meanExpr] = GENES.global_de[gi];
        let perTargetHtml = "";
        if (CAPS.has_per_target_de && prioIdx !== undefined && GENES.per_target_de[prioIdx]) {
          const tgtRows = DATA.de_targets.map(([tName, nCells], ti) => {
            const pair = GENES.per_target_de[prioIdx][ti];
            return { tName, nCells, lfc: pair[0], nl10: pair[1] };
          }).sort((a, b) => Math.abs(b.lfc) - Math.abs(a.lfc));
          const maxAbs = Math.max(...tgtRows.map(r => Math.abs(r.lfc)), 0.25);

          perTargetHtml = `
            <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--border);">
              <h3 style="font-size:14px;font-weight:600;margin:0 0 4px 0;">By perturbation</h3>
              <p class="card-sub" style="margin-bottom:10px;">log2FC vs control for each single-target perturbation (cells in parentheses; &#9733; padj &le; 0.05).</p>
              <div class="bar-list">
                ${tgtRows.map(r => {
                  const pct = Math.min(50, (Math.abs(r.lfc) / maxAbs) * 50);
                  const dir = r.lfc >= 0 ? "up" : "down";
                  const sigStar = r.nl10 >= 1.301 ? " &#9733;" : "";
                  return `
                    <div class="div-row" style="grid-template-columns:130px minmax(0,1fr) 120px;">
                      <div class="bar-label">${esc(r.tName)} <span class="muted" style="font-weight:400;">(${r.nCells})</span></div>
                      <div class="div-track"><div class="div-zero"></div><div class="div-fill ${dir}" style="width:${pct.toFixed(1)}%"></div></div>
                      <div class="bar-val">${fmtSigned(r.lfc)}${sigStar}</div>
                    </div>
                  `;
                }).join("")}
              </div>
            </div>
          `;
        } else if (CAPS.has_per_target_de && prioIdx === undefined) {
          perTargetHtml = `<div class="empty-note" style="margin-top:12px;">Per-perturbation breakdown is precomputed for top-program &amp; significant DE genes; global DE stats are shown above.</div>`;
        }

        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Expression Change</h2>
                <p class="card-sub">Perturbed vs control cells, measured on the original counts.</p>
              </div>
            </div>
            <div class="kpi-grid stat-strip" style="margin-bottom:0;">
              <div class="kpi-card"><div class="kpi-label">log2FC</div><div class="kpi-val" style="font-size:18px;">${fmtSigned(lfc, 3)}</div></div>
              <div class="kpi-card"><div class="kpi-label">padj (BH)</div><div class="kpi-val" style="font-size:18px;">${fmtSci(padj)}</div></div>
              ${pctPert != null ? `<div class="kpi-card"><div class="kpi-label">Expressing (pert / ctrl)</div><div class="kpi-val" style="font-size:18px;">${pctPert.toFixed(1)}% / ${pctCtrl.toFixed(1)}%</div></div>` : ""}
              ${meanExpr != null ? `<div class="kpi-card"><div class="kpi-label">Mean log1p</div><div class="kpi-val" style="font-size:18px;">${meanExpr.toFixed(2)}</div></div>` : ""}
            </div>
            ${perTargetHtml}
          </div>
        `);
      }

      // 4. Cell State & Phase Expression Card
      if (CAPS.has_cell_expr && prioIdx !== undefined && GENES.cell_expr[prioIdx] && GENES.cell_expr[prioIdx].length) {
        const vals = GENES.cell_expr[prioIdx];
        const maxMean = Math.max(...vals.map(v => v[0]), 0.1);
        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Expression by Cell State</h2>
                <p class="card-sub">Bar = mean log1p expression; value = mean (share of cells expressing).</p>
              </div>
            </div>
            <div class="bar-list">
              ${DATA.cell_expr_groups.map(([gType, gLbl, gCnt], idx) => {
                const [mu, pctExp] = vals[idx];
                const barW = 100 * mu / maxMean;
                const head = (idx === 0 || DATA.cell_expr_groups[idx - 1][0] !== gType) ? `<div class="group-label">${esc(gType)}</div>` : "";
                return `${head}
                  <div class="bar-row" style="grid-template-columns:230px minmax(0,1fr) 125px;">
                    <div class="bar-label" style="font-family:var(--font-sans);font-size:12px;" title="${esc(gLbl)}">${esc(gLbl)}</div>
                    <div class="bar-track"><div class="bar-fill" style="width:${barW.toFixed(1)}%;"></div></div>
                    <div class="bar-val">${mu.toFixed(2)} (${pctExp.toFixed(0)}%)</div>
                  </div>
                `;
              }).join("")}
            </div>
          </div>
        `);
      }

      // 5. Co-Program Partners & Interactive Landscape Plot
      const partnerHtml = (CAPS.has_co_partners && prioIdx !== undefined && GENES.co_partners[prioIdx] && GENES.co_partners[prioIdx].length) ? `
        <div style="margin-bottom:16px;">
          <h3 style="font-size:14px;font-weight:600;margin:0 0 6px 0;">Partner genes</h3>
          <p class="card-sub">Most similar loading profile across all ${PROGS.length} programs (cosine r).</p>
          <div class="chip-row">
            ${GENES.co_partners[prioIdx].map(([oIdx, cosR]) =>
              `<button class="chip-btn gene-partner-btn" data-gidx="${oIdx}">${esc(GENES.names[oIdx])} <span class="muted">r=${cosR.toFixed(2)}</span></button>`
            ).join("")}
          </div>
        </div>
      ` : "";

      const landscapeSvg = renderLandscapeSvg(gi);

      if (partnerHtml || landscapeSvg) {
        parts.push(`
          <div class="card">
            <div class="card-head">
              <div>
                <h2 class="card-title">Related Genes</h2>
                <p class="card-sub">Select a partner or a point to open that gene.</p>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
                ${(state.landscapeMode === "volcano" && CAPS.has_per_target_de && DATA.de_targets && DATA.de_targets.length) ? `
                  <select class="select" id="gene-volcano-tgt" aria-label="Volcano comparison">
                    <option value="global" ${state.volcanoTarget === "global" ? "selected" : ""}>Perturbed vs Control</option>
                    ${DATA.de_targets.map(([tName, nc], ti) =>
                      `<option value="${ti}" ${String(state.volcanoTarget) === String(ti) ? "selected" : ""}>${esc(tName)} vs Control (${nc})</option>`
                    ).join("")}
                  </select>
                ` : ""}
                ${(CAPS.has_gene_de && CAPS.has_w_weights) ? `
                  <div class="subtabs" id="gene-land-tabs">
                    <button class="subtab ${state.landscapeMode === "volcano" ? "active" : ""}" data-lmode="volcano">DE Volcano</button>
                    <button class="subtab ${state.landscapeMode === "tau" ? "active" : ""}" data-lmode="tau">Specificity vs Loading</button>
                  </div>
                ` : ""}
              </div>
            </div>
            ${partnerHtml}
            ${landscapeSvg}
          </div>
        `);
      }

      container.innerHTML = parts.join("");

      container.querySelectorAll(".gene-prog-link, .gene-prog-row").forEach(b => {
        b.addEventListener("click", () => openProgram(Number(b.dataset.pidx), gName));
        b.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openProgram(Number(b.dataset.pidx), gName); } });
      });
      container.querySelectorAll(".gene-partner-btn").forEach(b =>
        b.addEventListener("click", () => {
          state.geneIdx = Number(b.dataset.gidx);
          renderGeneList();
          renderGeneDetail();
        })
      );
      bindSvgTips(container, el => {
        if (el.dataset.gidx !== undefined) {
          state.geneIdx = Number(el.dataset.gidx);
          renderGeneList();
          renderGeneDetail();
        }
      });
      const vSel = container.querySelector("#gene-volcano-tgt");
      if (vSel) vSel.addEventListener("change", e => { state.volcanoTarget = e.target.value; renderGeneDetail(); });
      const lTabs = container.querySelector("#gene-land-tabs");
      if (lTabs) lTabs.querySelectorAll(".subtab").forEach(b =>
        b.addEventListener("click", () => { state.landscapeMode = b.dataset.lmode; renderGeneDetail(); })
      );
    }

    function renderLandscapeSvg(activeGi) {
      const idxList = DATA.landscape_idx || [];
      if (!idxList.length) return "";
      const pts = [];
      const mode = state.landscapeMode;
      const vTgt = state.volcanoTarget;
      const prioMap = GENES.priority_map || {};

      const allPts = new Set(idxList);
      allPts.add(activeGi);

      allPts.forEach(gi => {
        if (mode === "volcano" && CAPS.has_gene_de) {
          if (vTgt !== "global" && CAPS.has_per_target_de) {
            const pi = prioMap[gi];
            const tIdx = Number(vTgt);
            if (pi !== undefined && GENES.per_target_de[pi] && GENES.per_target_de[pi][tIdx]) {
              const pair = GENES.per_target_de[pi][tIdx];
              pts.push({ gi, x: pair[0], y: Math.min(pair[1], 50) });
            }
          } else if (GENES.global_de[gi]) {
            pts.push({ gi, x: GENES.global_de[gi][0], y: Math.min(GENES.global_de[gi][1], 50) });
          }
        } else if (CAPS.has_w_weights && GENES.tau[gi] != null && GENES.max_w[gi] != null) {
          pts.push({ gi, x: GENES.tau[gi], y: GENES.max_w[gi] });
        }
      });
      if (!pts.length) return "";

      const W = 720, H = 270, padL = 48, padR = 20, padT = 18, padB = 34;
      const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
      let minX = Math.min(...xs), maxX = Math.max(...xs);
      if (mode === "volcano") {
        const bound = Math.max(Math.abs(minX), Math.abs(maxX), 0.5);
        minX = -bound; maxX = bound;
      } else {
        minX = 0; maxX = 1;
      }
      const minY = 0, maxY = Math.max(...ys, 1);

      const sx = x => padL + ((x - minX) / Math.max(maxX - minX, 1e-6)) * (W - padL - padR);
      const sy = y => H - padB - ((y - minY) / Math.max(maxY - minY, 1e-6)) * (H - padT - padB);

      const circles = pts.map(p => {
        const isAct = p.gi === activeGi;
        const cx = sx(p.x).toFixed(1), cy = sy(p.y).toFixed(1);
        const col = isAct
          ? "var(--accent)"
          : (mode === "volcano"
            ? (p.y >= 1.301 ? (p.x >= 0 ? "var(--signal-up)" : "var(--signal-down)") : "var(--text-tertiary)")
            : "var(--accent-teal)");
        const r = isAct ? 6 : 3.1;
        const op = isAct ? 1 : 0.65;
        const tip = `<b>${esc(GENES.names[p.gi])}</b><br/>${mode === "volcano" ? `log2FC: ${p.x.toFixed(2)}<br/>&minus;log10(padj): ${p.y.toFixed(2)}` : `&tau;: ${p.x.toFixed(2)}<br/>Max W: ${p.y.toFixed(2)}`}`;
        return `<circle class="land-pt" data-gidx="${p.gi}" data-tip="${esc(tip)}" cx="${cx}" cy="${cy}" r="${r}" fill="${col}" fill-opacity="${op}" ${isAct ? 'stroke="var(--bg-surface)" stroke-width="2"' : ""} style="cursor:pointer;" />`;
      }).join("");

      const activePt = pts.find(p => p.gi === activeGi);
      const labelHtml = activePt
        ? `<text x="${Math.min(sx(activePt.x) + 9, W - 90).toFixed(1)}" y="${Math.max(sy(activePt.y) - 6, 16).toFixed(1)}" fill="var(--text-primary)" font-size="12" font-weight="600" font-family="var(--font-mono)">${esc(GENES.names[activeGi])}</text>`
        : "";

      const cmpName = (mode === "volcano" && vTgt !== "global" && DATA.de_targets[Number(vTgt)])
        ? `${DATA.de_targets[Number(vTgt)][0]} vs Control`
        : "Perturbed vs Control";
      const xAxisLbl = mode === "volcano" ? `log2 Fold Change (${cmpName})` : "Program Specificity (\u03c4)";
      const yAxisLbl = mode === "volcano" ? "-log10(padj)" : "Max W Loading";

      return `
        <div class="svg-box">
          <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(xAxisLbl)} vs ${esc(yAxisLbl)}">
            ${mode === "volcano" ? `<line x1="${sx(0).toFixed(1)}" y1="${padT}" x2="${sx(0).toFixed(1)}" y2="${H - padB}" stroke="var(--border-strong)" stroke-dasharray="3,3" />` : ""}
            ${mode === "volcano" && maxY >= 1.301 ? `<line x1="${padL}" y1="${sy(1.301).toFixed(1)}" x2="${W - padR}" y2="${sy(1.301).toFixed(1)}" stroke="var(--border-strong)" stroke-dasharray="3,3" />` : ""}
            <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
            <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
            ${circles}
            ${labelHtml}
            <text x="${(W / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--text-secondary)" font-size="12">${esc(xAxisLbl)}</text>
            <text x="14" y="${(H / 2).toFixed(1)}" text-anchor="middle" fill="var(--text-secondary)" font-size="12" transform="rotate(-90 14 ${(H / 2).toFixed(1)})">${esc(yAxisLbl)}</text>
          </svg>
        </div>
      `;
    }

    // -----------------------------------------------------------------------
    // Global Spotlight Search (Cmd/Ctrl+K or /)
    // -----------------------------------------------------------------------
    function openSpotlight() {
      const m = document.getElementById("spotlight-modal");
      m.classList.add("open");
      const inp = document.getElementById("spotlight-input");
      inp.value = "";
      inp.focus();
      renderSpotlightResults("");
    }

    function closeSpotlight() {
      document.getElementById("spotlight-modal").classList.remove("open");
    }

    function renderSpotlightResults(qRaw) {
      const q = qRaw.trim().toLowerCase();
      const resEl = document.getElementById("spotlight-results");
      const pMatches = PROGS.filter(p => !q || p.name.toLowerCase().includes(q) || p.annotation.toLowerCase().includes(q)).slice(0, 8);
      const gMatches = [];
      if (CAPS.has_genes && q.length >= 1) {
        for (let i = 0; i < GENES.names.length && gMatches.length < 12; i++) {
          if (GENES.names[i].toLowerCase().includes(q)) gMatches.push(i);
        }
      }
      if (!pMatches.length && !gMatches.length) {
        resEl.innerHTML = `<div class="modal-empty">No matching programs or genes.</div>`;
        return;
      }
      resEl.innerHTML = [
        ...pMatches.map(p => `
          <button class="list-item spot-prog" data-pidx="${p.idx}">
            <div class="list-item-top"><span class="list-item-title">${esc(p.name)}</span><span class="badge badge-accent">Program</span></div>
            <div class="list-item-sub">${esc(p.annotation)}</div>
          </button>
        `),
        ...gMatches.map(gi => `
          <button class="list-item spot-gene" data-gidx="${gi}">
            <div class="list-item-top"><span class="list-item-title">${esc(GENES.names[gi])}</span><span class="badge">Gene &rarr; ${esc(PROGS[GENES.primary_prog[gi]].name)}</span></div>
          </button>
        `),
      ].join("");

      resEl.querySelectorAll(".spot-prog").forEach(b => b.addEventListener("click", () => {
        closeSpotlight();
        openProgram(Number(b.dataset.pidx), null);
      }));
      resEl.querySelectorAll(".spot-gene").forEach(b => b.addEventListener("click", () => {
        closeSpotlight();
        openGeneByIdx(Number(b.dataset.gidx), null);
      }));
    }

    // Wire inputs & keyboard shortcuts
    function initEvents() {
      document.getElementById("dir-search").addEventListener("input", e => {
        state.dirQuery = e.target.value;
        renderDirectory();
      });
      document.getElementById("prog-search").addEventListener("input", e => {
        state.progQuery = e.target.value;
        renderProgramList();
      });
      document.getElementById("gene-search").addEventListener("input", e => {
        state.geneQuery = e.target.value;
        state.geneLimit = 150;
        renderGeneList();
      });
      document.getElementById("gene-sort").addEventListener("change", e => {
        state.geneSort = e.target.value;
        renderGeneList();
      });

      document.getElementById("open-spotlight").addEventListener("click", openSpotlight);
      document.getElementById("spotlight-modal").addEventListener("click", e => {
        if (e.target.id === "spotlight-modal") closeSpotlight();
      });
      document.getElementById("spotlight-input").addEventListener("input", e => renderSpotlightResults(e.target.value));

      // Delegated overview clicks
      document.getElementById("overview-highlights").addEventListener("click", e => {
        const gBtn = e.target.closest(".ov-gene-link");
        if (gBtn) { openGeneByName(gBtn.dataset.gene, "Summary"); return; }
        const pBtn = e.target.closest(".ov-prog-link");
        if (pBtn) { openProgram(Number(pBtn.dataset.pidx), "Summary"); }
      });

      const themeBtn = document.getElementById("theme-toggle-btn");
      if (themeBtn) {
        const syncThemeBtn = () => {
          themeBtn.textContent = state.theme === "dark" ? "Light mode" : "Dark mode";
        };
        syncThemeBtn();
        themeBtn.addEventListener("click", () => {
          state.theme = state.theme === "dark" ? "light" : "dark";
          if (document.documentElement && document.documentElement.setAttribute) {
            document.documentElement.setAttribute("data-theme", state.theme);
          }
          try { if (typeof localStorage !== "undefined") localStorage.setItem("deltanmf_theme", state.theme); } catch (_) {}
          syncThemeBtn();
          if (state.tab === "overview") renderOverview();
          if (state.tab === "programs") renderProgramDetail();
        });
      }

      document.addEventListener("keydown", e => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
          e.preventDefault();
          openSpotlight();
        } else if (e.key === "Escape") {
          closeSpotlight();
        } else if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
          e.preventDefault();
          openSpotlight();
        }
      });
    }

    initChrome();
    renderProgramFilters();
    renderGeneControls();
    initEvents();
    renderOverview();

    // Expose renderers for headless smoke validation if needed
    window.__DELTANMF_TEST__ = { renderOverview, renderProgramDetail, renderGeneDetail, switchTab, openProgram, openGeneByIdx };
  })();
  </script>
</body>
</html>
"""


def render_html_from_payload(payload: Dict[str, Any]) -> str:
    payload_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    # Prevent premature </script> termination inside inline JSON
    payload_json = payload_json.replace("</", "<\\/")
    title_esc = html.escape(str(payload["meta"]["title"]))
    return HTML_TEMPLATE.replace("__TITLE__", title_esc).replace("__PAYLOAD_JSON__", payload_json)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deterministically generate an interactive DeltaNMF HTML explorer from model outputs."
    )
    p.add_argument("--deltanmf-outdir", type=Path, default=None,
                   help="Output directory from `deltanmf` skill (results/, data/, posthoc/)")
    p.add_argument("--h5ad", type=Path, default=None,
                   help="Optional .h5ad path for gene symbol mapping, cell states, and DE")
    p.add_argument("--model-dir", type=Path, default=None,
                   help="Legacy model dir with top_genes_and_regulators_per_program_fixed.xlsx and limma CSV")
    p.add_argument("--w-matrix", type=Path, default=None, help="Raw W matrix CSV/TSV (genes x programs)")
    p.add_argument("--h-matrix", type=Path, default=None, help="Raw H matrix CSV/TSV (cells x programs)")
    p.add_argument("--meta", type=Path, default=None, help="Cell metadata CSV/TSV")
    p.add_argument("--ntc-label", default="NTC", help="Control label in metadata target column")
    p.add_argument("--target-col", default="target", help="Metadata column with perturbation target")
    p.add_argument("--limma", type=Path, default=None, help="Precomputed limma CSV/XLSX")
    p.add_argument("--ora", type=Path, default=None, help="Optional ORA enrichment CSV/TSV/XLSX")
    p.add_argument("--gene-de", type=Path, default=None, help="Optional external gene-level DE CSV/TSV")
    p.add_argument("--annotations", type=Path, default=None,
                   help="Optional JSON file mapping program names -> curated biological descriptions")
    p.add_argument("--programs", nargs="*", default=None, help="Specific program names to include")
    p.add_argument("--padj-thresh", type=float, default=0.05)
    p.add_argument("--top-n-genes", type=int, default=100)
    p.add_argument("--top-n-ora", type=int, default=20)
    p.add_argument("--title", default="DeltaNMF \u2014 Program & Gene Explorer")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="default <deltanmf-outdir>/report.html, else deltanmf_report.html")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    w_df = pd.DataFrame()
    h_df = pd.DataFrame()
    top_genes_df = pd.DataFrame()
    top_hweight_df = pd.DataFrame()
    reg_primary = pd.DataFrame()
    reg_secondary = pd.DataFrame()
    primary_reg_label = "Differential Usage (limma)"
    secondary_reg_label = "Rank-Sum Usage Stats"
    ora_df = pd.DataFrame()
    gsea_df = pd.DataFrame()
    disease_de_df = pd.DataFrame()
    cnmf_df = pd.DataFrame()
    external_gene_de = pd.DataFrame()
    gene_de_tables: List[Dict[str, Any]] = []
    summary_md = ""
    figures: List[List[str]] = []
    meta_df = pd.DataFrame()
    advisories: List[Dict[str, str]] = []
    diagnostics: Dict[str, Any] = {}
    h5ad_path: Optional[Path] = args.h5ad
    run_label = "custom_inputs"
    sources: Dict[str, Dict[str, str]] = {}  # INPUT_CATALOG key -> what was loaded

    if args.deltanmf_outdir is not None:
        outdir = args.deltanmf_outdir
        run_label = outdir.name
        results_dir = outdir / "results"
        diagnostics = load_run_diagnostics(outdir)
        diag_files = [f for f in (results_dir / "run_config.json", outdir / "pipeline.json") if f.exists()]
        diag_files += sorted((outdir / "kselect").glob("**/kselect_stage*.json")) if (outdir / "kselect").exists() else []
        if diag_files:
            sources["diagnostics"] = _describe_source(diag_files)

        h_df, scale_advisory = load_h_matrix(args.h_matrix, results_dir)
        if not h_df.empty:
            if args.h_matrix:
                h_files = [args.h_matrix]
            elif (results_dir / "H.csv").exists():
                h_files = [results_dir / "H.csv"]
            else:
                h_files = [f for f in (results_dir / "H_stage1.csv", results_dir / "H_stage2.csv") if f.exists()]
            sources["h"] = _describe_source(h_files, h_df, "cells × programs")
        if scale_advisory:
            advisories.append({"title": "Two-Stage Scale Shift Note", "body": scale_advisory})

        if h5ad_path is None and (outdir / "data").exists():
            cands = sorted((outdir / "data").glob("*.h5ad"))
            h5ad_path = choose_best_h5ad(cands, h_df.index if not h_df.empty else None)

        w_path = results_dir / ("W_combined.csv" if (results_dir / "W_combined.csv").exists() else "W.csv")
        if w_path.exists():
            w_raw = pd.read_csv(w_path, index_col=0)
            w_df = map_ensembl_to_symbols(w_raw, h5ad_path)
            sources["w"] = _describe_source(w_path, w_df, "genes × programs")

        # Regulators, in order: program_stats limma, de.py --results (often covariate-adjusted), program_stats
        # Mann-Whitney (its baseline-vs-control rows carry the stage scale shift). Gene-level de.py runs feed the
        # Gene DE card. A de_all.csv counts as program-level when its features are program names.
        posthoc = outdir / "posthoc"
        prog_names = set(map(str, w_df.columns)) if not w_df.empty else set()
        reg_tables, gene_de_paths = [], []
        for pth in sorted(posthoc.glob("stats*/usage_stats.csv")):
            d = pd.read_csv(pth)
            reg_tables.append((2 if regulator_label(pth, d).startswith("Mann") else 0, pth, d))
        for pth in sorted(posthoc.glob("*/de_all.csv"), reverse=True):
            feats = set(pd.read_csv(pth, usecols=["feature"], nrows=500)["feature"].astype(str))
            if prog_names and feats <= prog_names:
                reg_tables.append((1, pth, pd.read_csv(pth)))
            else:
                gene_de_paths.append(pth)
        reg_tables.sort(key=lambda x: x[0])
        for slot, (_, pth, d) in zip(("primary", "secondary"), reg_tables):
            lbl = regulator_label(pth, d)
            if slot == "primary":
                reg_primary, primary_reg_label = d, lbl
            else:
                reg_secondary, secondary_reg_label = d, lbl
            sources[f"reg_{slot}"] = _describe_source(pth, d, lbl)
        if len(reg_tables) > 2:
            advisories.append({"title": "More regulator tables",
                               "body": "Only the first two are shown: " + ", ".join(str(t[1].relative_to(outdir)) for t in reg_tables)})
        for pth in gene_de_paths:
            gene_de_tables.append({"label": pth.parent.name, "rows": gene_de_summary(pth, args.padj_thresh)})
        if gene_de_paths:
            sources["gene_de_tables"] = _describe_source(gene_de_paths, note=f"{len(gene_de_paths)} de.py run(s)")

        if (outdir / "SUMMARY.md").exists():
            summary_md = (outdir / "SUMMARY.md").read_text(encoding="utf-8")
            sources["summary"] = _describe_source(outdir / "SUMMARY.md", note=f"{len(summary_md.splitlines())} lines")

        pngs = [p for p in sorted((outdir / "figures").glob("*.png")) if p.stat().st_size < 8e6]  # skip huge renders
        figures = [[p.stem, "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()] for p in pngs]
        if pngs:
            sources["figures"] = _describe_source(pngs, note=f"{len(pngs)} PNG")

        # ORA & GSEA
        enrich_dir = outdir / "posthoc" / "enrich"
        if enrich_dir.exists():
            ora_paths = [p for p in sorted(enrich_dir.glob("*_ora.csv")) if not p.name.endswith("_top5.csv")]
            if ora_paths:
                ora_df = pd.concat([pd.read_csv(p) for p in ora_paths], ignore_index=True)
                sources["ora"] = _describe_source(ora_paths, ora_df, "terms × fields")

            gsea_paths = [p for p in sorted(enrich_dir.glob("*_gsea.csv")) if not p.name.endswith("_top5.csv")]
            if gsea_paths:
                gsea_df = pd.concat([pd.read_csv(p) for p in gsea_paths], ignore_index=True)
                sources["gsea"] = _describe_source(gsea_paths, gsea_df, "terms × fields")

        # Disease DE enrichment
        enrich_de_dir = outdir / "posthoc" / "enrich_de"
        if enrich_de_dir.exists():
            dis_frames = []
            for p in sorted(enrich_de_dir.glob("*.csv")):
                if p.name.endswith("_top5.csv"):
                    continue
                d = pd.read_csv(p)
                d["_source"] = p.stem
                dis_frames.append(d)
            if dis_frames:
                disease_de_df = pd.concat(dis_frames, ignore_index=True)
                sources["disease"] = _describe_source(
                    [p for p in sorted(enrich_de_dir.glob("*.csv")) if not p.name.endswith("_top5.csv")], disease_de_df
                )

        # cNMF reproducibility match
        cnmf_path = outdir / "posthoc" / "compare_cnmf" / "best_match.csv"
        if cnmf_path.exists():
            cnmf_df = pd.read_csv(cnmf_path)
            sources["cnmf"] = _describe_source(cnmf_path, cnmf_df)

    if args.model_dir is not None:
        run_label = args.model_dir.name
        xlsx_path = args.model_dir / "top_genes_and_regulators_per_program_fixed.xlsx"
        limma_path = args.model_dir / "limma_program_vs_target_results.csv"
        if xlsx_path.exists():
            sheets = list_xlsx_sheets(xlsx_path)
            if "Top_Genes" in sheets:
                top_genes_df = read_xlsx_sheet(xlsx_path, "Top_Genes")
            if "Top_Regulators_Hweight" in sheets:
                top_hweight_df = read_xlsx_sheet(xlsx_path, "Top_Regulators_Hweight")
                top_hweight_df.columns = [c.replace("_H_", "_") for c in top_hweight_df.columns]
            if "ORA_Significant" in sheets:
                ora_df = read_xlsx_sheet(xlsx_path, "ORA_Significant")
                sources["ora"] = _describe_source(xlsx_path, ora_df, "ORA_Significant sheet")
            sources["model_dir"] = _describe_source(xlsx_path, top_genes_df, "Top_Genes sheet")
        if limma_path.exists():
            reg_primary = pd.read_csv(limma_path)
            sources["reg_primary"] = _describe_source(limma_path, reg_primary, primary_reg_label)

    if args.w_matrix is not None:
        run_label = args.w_matrix.stem
        sep = "\t" if args.w_matrix.suffix.lower() in {".tsv", ".txt"} else ","
        w_df = map_ensembl_to_symbols(pd.read_csv(args.w_matrix, sep=sep, index_col=0), h5ad_path)
        sources["w"] = _describe_source(args.w_matrix, w_df, "genes × programs")

    if args.meta is not None:
        sep = "\t" if args.meta.suffix.lower() in {".tsv", ".txt"} else ","
        meta_df = pd.read_csv(args.meta, sep=sep, index_col=0)
        sources["meta"] = _describe_source(args.meta, meta_df, "cells × fields")

    if args.h_matrix is not None and h_df.empty:
        h_df, _ = load_h_matrix(args.h_matrix, None)
        sources["h"] = _describe_source(args.h_matrix, h_df, "cells × programs")

    if args.limma is not None:
        if args.limma.suffix.lower() in {".xlsx", ".xlsm"} and "_summary" in list_xlsx_sheets(args.limma):
            reg_primary = load_limma_from_cad_workbook(args.limma)
        else:
            reg_primary = read_table(args.limma)
        sources["reg_primary"] = _describe_source(args.limma, reg_primary, primary_reg_label)
        if run_label == "custom_inputs":
            run_label = args.limma.name
    elif reg_primary.empty and not h_df.empty and not meta_df.empty:
        reg_primary = compute_limma_like_from_h(
            h_df, meta_df, ntc_label=args.ntc_label, target_col=args.target_col
        )
        primary_reg_label = "limma moderated t vs control (computed from H + --meta)"
        sources["reg_primary"] = {"source": "computed from H + metadata", "detail": primary_reg_label}

    if args.ora is not None:
        ora_df = read_table(args.ora)
        sources["ora"] = _describe_source(args.ora, ora_df)

    if args.gene_de is not None:
        external_gene_de = read_table(args.gene_de)
        sources["gene_de"] = _describe_source(args.gene_de, external_gene_de)

    if w_df.empty and top_genes_df.empty and reg_primary.empty:
        raise SystemExit(
            "No data loaded. Provide --deltanmf-outdir, --model-dir, --w-matrix/--h-matrix + --meta, or --limma."
        )

    expr_ctx = prepare_expression_and_states(h5ad_path=h5ad_path, h_df=h_df, meta_df=meta_df)
    if h5ad_path is not None and expr_ctx.get("has_expr"):
        sources["h5ad"] = _describe_source(h5ad_path, expr_ctx["obs"], "cells × obs fields")

    curated: Dict[str, str] = {}
    if args.annotations is not None:
        curated.update(json.loads(args.annotations.read_text(encoding="utf-8")))
        sources["annotations"] = _describe_source(args.annotations, note=f"{len(curated)} programs")

    # Determine canonical program list
    if args.programs:
        programs = args.programs
    elif not w_df.empty:
        programs = [str(c) for c in w_df.columns]
    elif not top_genes_df.empty:
        avail = [str(c) for c in top_genes_df.columns if re.match(r"^(NTC|Specific|baseline|case)_", str(c))]
        if not avail:
            avail = [str(c) for c in top_genes_df.columns]
        programs = avail
    else:
        programs = sorted(reg_primary["program"].astype(str).unique().tolist())

    payload = build_report_payload(
        title=args.title,
        run_label=run_label,
        programs=programs,
        w_df=w_df,
        top_genes_df=top_genes_df,
        top_hweight_df=top_hweight_df,
        h_df=h_df,
        expr_ctx=expr_ctx,
        reg_primary=reg_primary,
        reg_secondary=reg_secondary,
        primary_reg_label=primary_reg_label,
        secondary_reg_label=secondary_reg_label,
        ora_df=ora_df,
        gsea_df=gsea_df,
        disease_de_df=disease_de_df,
        cnmf_df=cnmf_df,
        external_gene_de=external_gene_de,
        curated_annotations=curated,
        advisories=advisories,
        diagnostics=diagnostics,
        padj_thresh=args.padj_thresh,
        top_n_genes=args.top_n_genes,
        top_n_ora=args.top_n_ora,
        summary_md=summary_md,
        figures=figures,
        gene_de_tables=gene_de_tables,
        inputs=[
            {"key": k, "label": lbl, "where": where, "unlocks": unlocks, "loaded": k in sources, **sources.get(k, {})}
            for k, lbl, where, unlocks in INPUT_CATALOG
        ],
    )

    html_out = render_html_from_payload(payload)
    if args.output is None:
        args.output = args.deltanmf_outdir / "report.html" if args.deltanmf_outdir else Path("deltanmf_report.html")
    args.output.write_text(html_out, encoding="utf-8")
    print(f"Wrote {args.output} ({len(programs)} programs, {len(html_out):,} bytes)")


if __name__ == "__main__":
    main()
