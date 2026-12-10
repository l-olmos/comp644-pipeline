"""Plain matplotlib charts for the final slides, from results/. Usage: python make_slide_charts.py [RESULTS] [OUT_DIR]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "slide_charts"
OUT.mkdir(parents=True, exist_ok=True)
j = lambda p: json.loads((R / p).read_text())
plt.style.use("default")
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 200})

# EDA: distinct sessions by kind
ing = j("ingest/ingest_report.json")
k = pd.Series(ing["sessions_by_kind"]).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(k.index, k.values)
for i, v in enumerate(k.values):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=10)
ax.set_title("Distinct sessions by kind (S + M)")
ax.set_ylabel("sessions")
fig.tight_layout(); fig.savefig(OUT / "eda_kinds.png"); plt.close(fig)

# linking by archive size
L = j("thread_links/links_summary.json")["summary"]
sizes = [1000, 10000, 50000, 100000]
fig, ax = plt.subplots(figsize=(6, 3.8))
for key, lab in [("C_pairs_user", "message by message"), ("B_centroid_user", "averaged vectors"),
                 ("D_lexical_user", "shared words")]:
    ax.plot(sizes, [L[str(s)][f"{key}_R@5"] for s in sizes], marker="o", label=lab)
ax.plot(sizes, [L[str(s)]["random_R@5"] for s in sizes], linestyle="--", color="gray", label="random")
ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(["1K", "10K", "50K", "100K"])
ax.set_ylim(0, 1); ax.set_xlabel("archive size (messages)"); ax.set_ylabel("recall@5")
ax.set_title("Related conversations found in the top 5")
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "linking_by_size.png"); plt.close(fig)

# many people vs one person
C = j("ml/ml_v2_report.json")["conditions"]
methods = [("cos_centroid", "averaged\nvectors"), ("pair_best3", "message by\nmessage"), ("lexical", "shared\nwords"),
           ("lr_v2", "logistic\nregression"), ("gbt_v2", "GBT")]
x = range(len(methods))
fig, ax = plt.subplots(figsize=(6.4, 3.8))
many = [C["many"]["link_R@5"][m] for m, _ in methods]
one = [C["one"]["link_R@5"][m] for m, _ in methods]
ax.bar([i - 0.2 for i in x], many, width=0.4, label="many simulated people")
ax.bar([i + 0.2 for i in x], one, width=0.4, label="one person")
for i, (a, b) in enumerate(zip(many, one)):
    ax.text(i - 0.2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=9)
    ax.text(i + 0.2, b, f"{b:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels([l for _, l in methods], fontsize=10)
ax.set_ylim(0, 1); ax.set_ylabel("recall@5"); ax.set_title("Recall@5 by method and archive type")
ax.legend(fontsize=10, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "many_vs_one.png"); plt.close(fig)

# streaming: threads as conversations arrive
b = pd.read_csv(R / "stream/batches.csv")
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(b["arrivals"].cumsum(), b["threads_total"], label="threads")
ax.plot(b["arrivals"].cumsum(), b["largest_thread"], label="largest thread")
ax.set_xlabel("conversations arrived"); ax.set_ylabel("count")
ax.set_title("Streaming: threads as conversations arrive")
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "stream_threads.png"); plt.close(fig)
print("charts in", OUT)
