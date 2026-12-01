"""Process map of a DeltaNMF analysis: planned steps, decisions, outputs, and the current step.

State is kept in <outdir>/pipeline.json. Every call re-renders:
  terminal   text map (printed)
  pipeline.md    Mermaid flowchart (renders on GitHub / VS Code / Obsidian)
  pipeline.html  same flowchart, open in a browser (loads mermaid.js from a CDN)

Usage:
  python scripts/pipeline_map.py init <outdir> --data data.h5ad [--goal "find perturbation-specific programs"]
  python scripts/pipeline_map.py set  <outdir> <step> [--status running] [--note "..."]... [--output path]... \
      [--label "..."] [--after <step>] [--replace-notes]
  python scripts/pipeline_map.py show <outdir>
Statuses: planned, running, waiting (on the user), done, skipped, failed.
A new <step> id is created after --after (default: just before 'report'), so post-hoc items added in order stay in order.
"""
import argparse
import html
import json
import sys
from pathlib import Path

STEPS = [
    ("inspect", "Inspect data"),
    ("treatment", "Data treatment"),
    ("mode", "One- vs two-stage"),
    ("k_select", "Choose K"),
    ("resources", "Resources / submission"),
    ("run", "Run DeltaNMF"),
    ("posthoc", "Post-hoc analysis"),
    ("report", "Summarize outputs"),
]
MARK = {"planned": "○", "running": "▶", "waiting": "?", "done": "✓", "skipped": "–", "failed": "✗"}
STYLE = {
    "planned": "fill:#f1f3f5,stroke:#adb5bd,color:#495057",
    "running": "fill:#fff3cd,stroke:#e0a800,stroke-width:3px,color:#000",
    "waiting": "fill:#cfe2ff,stroke:#0d6efd,stroke-width:3px,color:#000",
    "done": "fill:#d1e7dd,stroke:#198754,color:#000",
    "skipped": "fill:#ffffff,stroke:#adb5bd,stroke-dasharray:4 3,color:#868e96",
    "failed": "fill:#f8d7da,stroke:#dc3545,color:#000",
}


def _safe(t):
    """Mermaid label text: no quotes or raw angle brackets (they break the node syntax)."""
    return t.replace("->", "→").replace('"', "'").replace("<", "‹").replace(">", "›")


def mermaid(state):
    lines = ["flowchart TD"]
    for i, s in enumerate(state["steps"], 1):
        body = [f"<b>{MARK[s['status']]} {i}. {_safe(s['label'])}</b>"] + [_safe(n) for n in s["notes"]]
        body += [f"<i>→ {_safe(o)}</i>" for o in s["outputs"]]
        lines.append(f'  {s["id"]}["{"<br/>".join(body)}"]:::{s["status"]}')
    ids = [s["id"] for s in state["steps"]]
    lines += [f"  {x} --> {y}" for x, y in zip(ids, ids[1:])]
    lines += [f"  classDef {k} {v}" for k, v in STYLE.items()]
    return "\n".join(lines)


def text_map(state):
    cur = next((s["id"] for s in state["steps"] if s["status"] in ("running", "waiting", "failed")), None)
    out = [f"DeltaNMF plan: {state['data']}" + (f"  ({state['goal']})" if state.get("goal") else "")]
    for i, s in enumerate(state["steps"], 1):
        flag = "   <-- current" if s["id"] == cur else ""
        out.append(f" {MARK[s['status']]} {i}. {s['label']} [{s['status']}]{flag}")
        out += [f" │     {n}" for n in s["notes"]] + [f" │     -> {o}" for o in s["outputs"]]
    return "\n".join(out)


def render(d, state):
    (d / "pipeline.json").write_text(json.dumps(state, indent=2))
    m = mermaid(state)
    (d / "pipeline.md").write_text(f"# DeltaNMF process map\n\n```mermaid\n{m}\n```\n\n```\n{text_map(state)}\n```\n")
    (d / "pipeline.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>DeltaNMF process map</title>"
        "<body style='font-family:sans-serif;max-width:900px;margin:2em auto'>"
        f"<h2>DeltaNMF process map</h2><p>{html.escape(state['data'])}</p>"
        f"<pre class='mermaid'>\n{html.escape(m, quote=False)}\n</pre>"
        "<script type='module'>import m from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';"
        "m.initialize({startOnLoad:true,securityLevel:'loose'});</script></body>")
    print(text_map(state))
    print(f"\nmap: {d / 'pipeline.md'}  |  {d / 'pipeline.html'}")


_s = {"data": "x", "steps": [{"id": "a", "label": "A", "status": "done", "notes": ['K="30"'], "outputs": ["r/"]},
                             {"id": "b", "label": "B", "status": "running", "notes": [], "outputs": []}]}
assert "a --> b" in mermaid(_s) and '"30"' not in mermaid(_s) and text_map(_s).splitlines()[-1].endswith("<-- current")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["init", "set", "show"])
    p.add_argument("outdir")
    p.add_argument("step", nargs="?")
    p.add_argument("--data")
    p.add_argument("--goal")
    p.add_argument("--status", choices=list(MARK))
    p.add_argument("--note", action="append", default=[])
    p.add_argument("--replace-notes", action="store_true")
    p.add_argument("--output", action="append", default=[])
    p.add_argument("--label")
    p.add_argument("--after")
    p.add_argument("--force", action="store_true", help="init: overwrite an existing map")
    a = p.parse_args()
    d = Path(a.outdir)
    f = d / "pipeline.json"

    if a.cmd == "init":
        if f.exists() and not a.force:
            sys.exit(f"{f} exists; use 'show', or init --force to start over")
        d.mkdir(parents=True, exist_ok=True)
        state = {"data": a.data or "?", "goal": a.goal,
                 "steps": [{"id": i, "label": l, "status": "planned", "notes": [], "outputs": []} for i, l in STEPS]}
        return render(d, state)
    if not f.exists():
        sys.exit(f"no map at {f}; run init first")
    state = json.loads(f.read_text())
    if a.cmd == "set":
        if not a.step:
            p.error("set needs a step id")
        steps = state["steps"]
        s = next((x for x in steps if x["id"] == a.step), None)
        if s is None:
            s = {"id": a.step, "label": a.label or a.step, "status": "planned", "notes": [], "outputs": []}
            ids = [x["id"] for x in steps]
            pos = ids.index(a.after) + 1 if a.after in ids else (ids.index("report") if "report" in ids else len(ids))
            steps.insert(pos, s)
        if a.label:
            s["label"] = a.label
        if a.status:
            s["status"] = a.status
        s["notes"] = (a.note if a.replace_notes else s["notes"] + a.note)
        s["outputs"] += [o for o in a.output if o not in s["outputs"]]
    render(d, state)


if __name__ == "__main__":
    main()
