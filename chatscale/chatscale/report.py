"""Turn a run's summary.csv into plots against archive size and a short report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

COLORS = {"raw": "#2a6f97", "summary": "#c9732c", "facts": "#6a994e", "hybrid": "#8e5ea2"}

PANELS = [
    ("sess_any@5", "Session Recall@5", "share of questions"),
    ("turn_any@5", "Turn-level Recall@5 (attribution)", "share of questions"),
    ("mean_index_mb", "Index size per history", "MB"),
    ("median_search_ms", "Search latency per query", "ms"),
    ("mean_embed_s", "Embedding time per history (this machine)", "seconds"),
    ("mean_extract_s", "LLM extraction time per history", "seconds"),
]


def _load(run_dir: Path) -> list[dict]:
    with (run_dir / "summary.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(v):
    return None if v in ("", "None", None) else float(v)


def growth_exponent(xs, ys) -> float | None:
    """Slope of log(y) vs log(x): 1.0 = linear growth with archive size."""
    pts = [(x, y) for x, y in zip(xs, ys) if y and y > 0]
    if len(pts) < 2:
        return None
    lx, ly = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(lx, ly, 1)[0])


def make_report(run_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _load(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    fmts = [f for f in meta["formats"]]
    series = {f: sorted([r for r in rows if r["format"] == f], key=lambda r: int(r["size"])) for f in fmts}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (col, title, unit) in zip(axes.flat, PANELS):
        plotted = False
        for f in fmts:
            xs = [int(r["size"]) for r in series[f]]
            ys = [_num(r.get(col)) for r in series[f]]
            is_rate = col.startswith(("sess", "turn"))
            # log-scale panels cannot show zeros (e.g. no extraction time for raw)
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None and (is_rate or y > 0)]
            if not pts:
                continue
            ax.plot(*zip(*pts), marker="o", label=f, color=COLORS.get(f), linewidth=2)
            plotted = True
        ax.set_xscale("log")
        if col.startswith(("sess", "turn")):
            ax.set_ylim(0, 1.02)
        elif plotted:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("messages in history")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3, which="both")
        if plotted:
            ax.legend(fontsize=8, frameon=False)
    hw = meta["hardware"]
    fig.suptitle(f"chatscale · {meta['n_questions']} questions · embedder {meta['embedder']['model']} · "
                 f"{hw['processor']}, {hw['cpu_logical_cores']} threads, {hw['ram_total_gb']} GB RAM", fontsize=11)
    fig.tight_layout()
    png = run_dir / "scaling.png"
    fig.savefig(png, dpi=130)

    lines = [f"# chatscale results: {run_dir.name}", "",
             f"- Questions: {meta['n_questions']} · sizes: {', '.join(f'{s:,}' for s in meta['sizes'])} messages",
             *([f"- {meta['question_coverage']['dropped_for_missing_evidence']} of "
                f"{meta['question_coverage']['questions_before_filter']} questions left out because an evidence "
                "session has no summary or facts; every format is scored on the same remaining questions"]
               if meta.get('question_coverage', {}).get('dropped_for_missing_evidence') else []),
             f"- Embedder: `{meta['embedder']['model']}` ({meta['embedder']['backend']}, {meta['embedder']['dim']}-dim)",
             f"- Indexed roles for raw: {meta['roles']}",
             f"- Extraction model: `{meta.get('extractions', {}).get('model', 'n/a')}`",
             f"- Machine: {hw['os']}, {hw['processor']}, {hw['cpu_logical_cores']} threads, {hw['ram_total_gb']} GB RAM",
             f"- Peak RAM of the whole run: {meta['peak_rss_mb']:,} MB "
             "(mostly the dataset file and embedding model in memory; see index MB for what a history needs)", "",
             "## Recall and cost by size", "",
             "| size | format | Session R@5 | Turn R@5 | index MB | search ms | embed s | extract s |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: (int(r["size"]), fmts.index(r["format"]))):
        def fmt(v, p=3):
            v = _num(v)
            return "–" if v is None else f"{v:.{p}f}"
        lines.append(f"| {int(r['size']):,} | {r['format']} | {fmt(r['sess_any@5'])} | {fmt(r['turn_any@5'])} | "
                     f"{fmt(r['mean_index_mb'], 2)} | {fmt(r['median_search_ms'], 2)} | "
                     f"{fmt(r['mean_embed_s'], 1)} | {fmt(r['mean_extract_s'], 1)} |")
    lines += ["", "## Growth exponents (log-log slope vs. message count; 1.0 = linear)", "",
              "| format | index MB | search ms | embed s |", "|---|---:|---:|---:|"]
    for f in fmts:
        xs = [int(r["size"]) for r in series[f]]
        ex = [growth_exponent(xs, [_num(r[c]) for r in series[f]]) for c in ("mean_index_mb", "median_search_ms", "mean_embed_s")]
        lines.append(f"| {f} | " + " | ".join("–" if e is None else f"{e:.2f}" for e in ex) + " |")
    lines += ["", "Turn R@5 is blank for summaries: a summary cannot point to a specific message.",
              "Extraction time comes from the machine that built the extraction bundle, not this one.",
              "", "![scaling](scaling.png)", ""]
    md = run_dir / "report.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    return md
