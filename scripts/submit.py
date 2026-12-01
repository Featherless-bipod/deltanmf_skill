"""Estimate resources for a DeltaNMF job and submit it to SLURM (or run it locally) on a chosen GPU.

Wraps any command, typically scripts/run_deltanmf.py or scripts/select_k.py. For those two it reads
the data shape (cheaply, from the .h5ad metadata) and estimates GPU memory, host RAM, run time and I/O.

Usage:
  python scripts/submit.py --gpu a100-80 --estimate -- python scripts/run_deltanmf.py --mode twostage ...
  python scripts/submit.py --gpu auto --partition gpu --account mylab --time 12:00:00 -- python scripts/run_deltanmf.py ...
  python scripts/submit.py --scheduler local -- python scripts/select_k.py ...
Options: --estimate (print only), --dry-run (write the sbatch file, do not submit), --data-remote
(the .h5ad still has to be copied to the cluster; adds transfer time at --net-mbps).
"""
import argparse
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# name: (VRAM GB, fp32 TFLOPS dense). Throughput numbers are vendor peaks.
GPUS = {
    "t4": (16, 8.1), "v100": (32, 15.7), "a10": (24, 31.2), "a5000": (24, 27.8), "a6000": (48, 38.7),
    "l4": (24, 30.3), "l40s": (48, 91.6), "a100-40": (40, 19.5), "a100-80": (80, 19.5),
    "h100": (80, 67.0), "h200": (141, 67.0), "b200": (180, 80.0),
}
EFFICIENCY = 0.3      # shortcut: fraction of peak reached by small-K matmuls; recalibrate from a --max-iter 200 test run
CPU_TFLOPS = 0.3      # effective, multi-core numpy/torch on a typical node
OVERHEAD_S = 120      # python start-up, imports, CD refits, CSV writing


def flops_mu(m, n, k, epochs):
    """deltanmf.nmf_torch.nmf_gpu_minibatch: W^T X, X H^T (2mnk each) + 15 inner H updates (2k^2 n each)."""
    return epochs * (4 * m * n * k + 30 * k * k * n)


def flops_adam(m, n, k, iters, fm):
    """deltanmf.models solvers: forward WH + backward (~6mnk), plus the W^T L W Laplacian term with FM."""
    return iters * (6 * m * n * k + (4 * m * m * k if fm else 0))


def read_shape(h5ad, cond, ntc, case):
    import anndata as ad
    a = ad.read_h5ad(h5ad, backed="r")
    m = a.n_vars
    if cond is None:
        return m, a.n_obs, 0
    c = a.obs[cond].astype(str)
    n_ctrl = int((c == str(ntc)).sum())
    n_case = int((c == str(case)).sum()) if case else a.n_obs - n_ctrl
    return m, n_ctrl, n_case


def estimate(cmd, gpu, data_remote, net_mbps, fs_mbps):
    p = argparse.ArgumentParser(add_help=False)
    for f in ("--h5ad", "--condition-key", "--ntc-key", "--case-key", "--mode", "--fm", "--stage", "--k1-grid", "--k2-grid", "--ratio"):
        p.add_argument(f)
    for f in ("--k1", "--k2", "--k-total", "--max-iter", "--n-reps", "--epochs", "--max-cells"):
        p.add_argument(f, type=int)
    a, _ = p.parse_known_args(cmd)
    if not a.h5ad:
        return None
    m, n_ctrl, n_case = read_shape(a.h5ad, a.condition_key, a.ntc_key, a.case_key)
    fm = a.fm not in (None, "none")
    script = next((Path(c).name for c in cmd if c.endswith(".py")), "")

    if script == "select_k.py":
        cap = a.max_cells or 10000
        nc, ns = min(n_ctrl, cap), min(n_case, cap)
        n = {"1": nc, "2": ns, "all": nc + ns}.get(a.stage or "1", nc)
        grid = [int(k) for k in ((a.k2_grid or "2,5,10,15,20,30") if a.stage == "2" else (a.k1_grid or "5,10,15,20,30,40")).split(",")]
        flops = sum(flops_mu(m, n, k, a.epochs or 100) * (a.n_reps or 5) for k in grid)
        vram = 3 * m * n * 4 / 1e9
        ram = 3 * m * (nc + ns) * 4 / 1e9 + m * (n_ctrl + n_case) * 4 / 1e9
        out_bytes = 1e4
    else:
        k1 = a.k1 or (a.k_total if a.mode == "onestage" else None)
        if a.k_total and a.mode != "onestage":
            c, s = (float(x) for x in (a.ratio or "1:2").split(":"))
            k1 = max(1, round(a.k_total * c / (c + s)))
            k2 = a.k_total - k1
        else:
            k2 = a.k2 or 0
        it = a.max_iter or 10000
        flops = flops_mu(m, n_ctrl, k1, 100) * 5 + flops_adam(m, n_ctrl, k1, it, fm)
        vram = 5 * m * n_ctrl * 4 / 1e9   # X, WH, residual, grads, Adam state (H is k x n, small)
        if a.mode == "twostage":
            flops += flops_mu(m, n_case, k2, 100) * 5 + flops_adam(m, n_case, k1 + k2, it, fm)
            vram = max(vram, 5 * m * n_case * 4 / 1e9)
        if fm:
            vram += 3 * m * m * 4 / 1e9   # S_E, L, D_E (dense genes x genes)
        ram = 3 * m * (n_ctrl + n_case) * 4 / 1e9 + (2 * m * m * 4 / 1e9 if fm else 0)
        out_bytes = 12 * ((n_ctrl + n_case) * (k1 + k2) + 2 * m * (k1 + k2))   # CSV ~12 bytes / value

    tflops = GPUS[gpu][1] * EFFICIENCY if gpu else CPU_TFLOPS
    compute_s = flops / (tflops * 1e12) + OVERHEAD_S
    in_mb = Path(a.h5ad).stat().st_size / 1e6
    read_s = in_mb / fs_mbps
    xfer_s = in_mb / net_mbps if data_remote else 0.0
    return {
        "genes_upper_bound": m, "control_cells": n_ctrl, "case_cells": n_case, "fm": fm,
        "input_file_mb": round(in_mb, 1),
        "gpu_mem_needed_gb": round(vram, 1),
        "host_ram_needed_gb": round(ram + in_mb / 1e3, 1),
        "est_compute_hours": round(compute_s / 3600, 2),
        "est_read_minutes": round(read_s / 60, 1),
        "est_transfer_minutes": round(xfer_s / 60, 1),
        "est_output_mb": round(out_bytes / 1e6, 1),
        "est_total_hours": round((compute_s + read_s + xfer_s) / 3600, 2),
        "note": "order-of-magnitude; calibrate by timing a --max-iter 200 run and scaling linearly",
    }


def pick_gpu(need_gb, allowed):
    fits = [g for g in allowed if GPUS[g][0] >= need_gb * 1.2]
    return min(fits, key=lambda g: (GPUS[g][0], -GPUS[g][1])) if fits else None


assert pick_gpu(10, ["t4", "a100-80"]) == "t4" and pick_gpu(30, ["t4", "a100-80"]) == "a100-80" and pick_gpu(500, ["h100"]) is None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="auto", help=f"auto, cpu, or one of {','.join(GPUS)}")
    p.add_argument("--allowed-gpus", default=",".join(GPUS), help="choices for --gpu auto (what your cluster has)")
    p.add_argument("--scheduler", choices=["slurm", "local"], default="slurm")
    p.add_argument("--estimate", action="store_true", help="print the estimate and exit")
    p.add_argument("--dry-run", action="store_true", help="write the job script but do not submit")
    p.add_argument("--partition")
    p.add_argument("--account")
    p.add_argument("--gres", help="override the GPU request, e.g. gpu:a100:1 (names differ per cluster)")
    p.add_argument("--time", help="walltime HH:MM:SS (default: 2x estimate, min 1h)")
    p.add_argument("--mem", help="host RAM, e.g. 64G (default: 1.5x estimate, min 16G)")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--setup", default="", help="shell lines run before the command, e.g. 'module load cuda; conda activate dnmf'")
    p.add_argument("--job-name", default="deltanmf")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--data-remote", action="store_true", help="input still has to be transferred to the cluster")
    p.add_argument("--net-mbps", type=float, default=50.0, help="transfer bandwidth MB/s for --data-remote")
    p.add_argument("--fs-mbps", type=float, default=200.0, help="cluster filesystem read bandwidth MB/s")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- followed by the command to run")
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        p.error("give the command after --")

    gpu = None if a.gpu in ("cpu", "auto") else a.gpu
    if gpu and gpu not in GPUS:
        p.error(f"unknown --gpu {gpu}; use --gres to request it directly")
    est = estimate(cmd, gpu, a.data_remote, a.net_mbps, a.fs_mbps)
    if a.gpu == "auto":
        allowed = a.allowed_gpus.split(",")
        gpu = (est and pick_gpu(est["gpu_mem_needed_gb"], allowed)) or max(allowed, key=lambda g: GPUS[g][0])
        est = est and estimate(cmd, gpu, a.data_remote, a.net_mbps, a.fs_mbps)
    if est:
        est["gpu"] = gpu or "cpu"
        if gpu and est["gpu_mem_needed_gb"] > GPUS[gpu][0]:
            est["warning"] = (f"needs ~{est['gpu_mem_needed_gb']} GB VRAM but {gpu} has {GPUS[gpu][0]} GB: "
                              "add --minibatch-ntc --hybrid-memory, subset genes/cells, or pick a bigger GPU")
        print(json.dumps(est, indent=2))
    if a.estimate:
        return

    if not a.setup and (REPO / ".venv" / "bin" / "activate").exists():
        a.setup = "source .venv/bin/activate"  # the env from scripts/setup_env.sh
    line = " ".join(shlex.quote(c) for c in cmd)
    log = Path(a.log_dir)
    log.mkdir(parents=True, exist_ok=True)
    if a.scheduler == "local":
        full = f"cd {shlex.quote(str(REPO))} && {a.setup + ' && ' if a.setup else ''}{line}"
        print(f"running locally, log: {log / a.job_name}.log")
        if not a.dry_run:
            with open(log / f"{a.job_name}.log", "w") as fh:
                sys.exit(subprocess.call(full, shell=True, stdout=fh, stderr=subprocess.STDOUT))
        return

    hours = max(1.0, 2 * est["est_total_hours"]) if est else 4.0
    walltime = a.time or f"{int(hours):02d}:{int((hours % 1) * 60):02d}:00"
    mem = a.mem or f"{max(16, math.ceil(1.5 * est['host_ram_needed_gb'])) if est else 64}G"
    gres = a.gres or (f"gpu:{gpu.split('-')[0]}:1" if gpu else None)
    sb = ["#!/bin/bash", f"#SBATCH --job-name={a.job_name}", f"#SBATCH --time={walltime}", f"#SBATCH --mem={mem}",
          f"#SBATCH --cpus-per-task={a.cpus}", f"#SBATCH --output={log}/%x-%j.out"]
    sb += [f"#SBATCH --partition={a.partition}"] * bool(a.partition) + [f"#SBATCH --account={a.account}"] * bool(a.account)
    sb += [f"#SBATCH --gres={gres}"] * bool(gres)
    sb += ["set -euo pipefail", f"cd {shlex.quote(str(REPO))}", a.setup, "nvidia-smi || true", f"time {line}"]
    path = log / f"{a.job_name}.sbatch"
    path.write_text("\n".join(x for x in sb if x) + "\n")
    print(f"wrote {path}")
    if not a.dry_run:
        subprocess.run(["sbatch", str(path)], check=True)


if __name__ == "__main__":
    main()
