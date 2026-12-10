"""Streaming simulation: conversations arrive day by day and are placed into threads as they come.

A producer thread writes one JSON Lines file per day of session dates (in date order, with a short pause between
files) into OUT/incoming/. Spark Structured Streaming reads that folder as a stream and runs two queries:

1. Weekly arrivals by kind: event-time window (7 days) with a watermark, complete-mode aggregation.
2. Thread assignment (foreachBatch): each micro-batch is joined with the static session-vector table
   (stream-static join); each new conversation joins the thread whose centroid it is most similar to if that
   similarity is at least the label-free threshold from prepare_vectors.py, otherwise it starts a new thread.
   Thread state (centroids, sizes) lives in the driver between batches.

After the stream ends, the threads are scored against LongMemEval's multi-session questions: share of
same-question evidence pairs placed in one thread, against a baseline that shuffles thread labels.

Usage: python stream_threads.py PARQUET_DIR VECTORS_DIR OUT_DIR [--delay 0.2] [--files-per-batch 5] [--memory 4g]
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
from ingest_spark import spark_session  # noqa: E402


def opt(name, default, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


class Threads:
    def __init__(self, threshold: float, dim: int = 384):
        self.thr = threshold
        self.sums = np.zeros((0, dim), np.float32)
        self.unit = np.zeros((0, dim), np.float32)
        self.sizes = np.zeros(0, np.int64)

    def add(self, v: np.ndarray) -> tuple[int, bool, float]:
        if len(self.sizes):
            sims = self.unit @ v
            best = int(np.argmax(sims))
            if sims[best] >= self.thr:
                self.sums[best] += v
                self.sizes[best] += 1
                self.unit[best] = self.sums[best] / (np.linalg.norm(self.sums[best]) or 1.0)
                return best, False, float(sims[best])
        self.sums = np.vstack([self.sums, v[None]])
        self.unit = np.vstack([self.unit, v[None]])
        self.sizes = np.append(self.sizes, 1)
        return len(self.sizes) - 1, True, float("nan")


def producer(vectors: pd.DataFrame, incoming: Path, delay: float, done: threading.Event):
    days = vectors.sort_values("session_time").groupby(vectors["session_time"].dt.strftime("%Y-%m-%d"))
    for day, g in days:
        tmp = incoming.parent / f".{day}.tmp"
        g[["session_key", "kind", "session_time", "n_user"]].assign(
            session_time=g["session_time"].dt.strftime("%Y-%m-%d %H:%M:%S")).to_json(tmp, orient="records", lines=True)
        tmp.rename(incoming / f"{day}.json")              # appear whole, never half-written
        time.sleep(delay)
    done.set()


def main():
    pq, vec_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    delay, per_batch, memory = opt("--delay", 0.2, float), opt("--files-per-batch", 5, int), opt("--memory", "4g")
    for d in ["incoming", "checkpoints", "assignments"]:
        shutil.rmtree(out / d, ignore_errors=True)
    (out / "incoming").mkdir(parents=True)
    threshold = json.loads((vec_dir / "threshold.json").read_text())["threshold"]
    vectors = pd.read_parquet(vec_dir / "session_vectors.parquet")
    print(f"{len(vectors):,} sessions over {vectors.session_time.dt.date.nunique()} days; threshold {threshold}")

    spark = spark_session(memory)
    from pyspark.sql import functions as F
    from pyspark.sql.types import IntegerType, StringType, StructField, StructType, TimestampType
    schema = StructType([StructField("session_key", StringType()), StructField("kind", StringType()),
                         StructField("session_time", TimestampType()), StructField("n_user", IntegerType())])
    static_vecs = spark.read.parquet(str(vec_dir / "session_vectors.parquet")).select("session_key", "vec")

    stream = (spark.readStream.schema(schema).option("maxFilesPerTrigger", per_batch)
              .option("timestampFormat", "yyyy-MM-dd HH:mm:ss").json(str(out / "incoming")))

    weekly = (stream.withWatermark("session_time", "2 days")
              .groupBy(F.window("session_time", "7 days"), "kind").count())
    q1 = (weekly.writeStream.outputMode("complete").format("memory").queryName("weekly_arrivals")
          .option("checkpointLocation", str(out / "checkpoints" / "weekly")).start())

    th = Threads(threshold)
    log, assigned = [], []

    def on_batch(df, batch_id):
        t = time.time()
        b = df.join(static_vecs, "session_key").toPandas().sort_values(["session_time", "session_key"])
        new = 0
        for r in b.itertuples(index=False):
            tid, is_new, sim = th.add(np.asarray(r.vec, np.float32))
            new += is_new
            assigned.append((r.session_key, r.kind, r.session_time, tid, is_new, sim, batch_id))
        log.append({"batch": batch_id, "arrivals": len(b), "new_threads": new, "threads_total": len(th.sizes),
                    "largest_thread": int(th.sizes.max()) if len(th.sizes) else 0,
                    "first_day": str(b.session_time.min().date()) if len(b) else None,
                    "ms": round((time.time() - t) * 1000)})

    q2 = (stream.writeStream.foreachBatch(on_batch)
          .option("checkpointLocation", str(out / "checkpoints" / "threads")).start())

    done = threading.Event()
    t0 = time.time()
    threading.Thread(target=producer, args=(vectors, out / "incoming", delay, done), daemon=True).start()
    while not done.is_set():
        time.sleep(1)
        if log:
            last = log[-1]
            print(f"  batch {last['batch']}: up to {last['first_day']}, {len(assigned):,} sessions, "
                  f"{last['threads_total']:,} threads, largest {last['largest_thread']}", flush=True)
    q1.processAllAvailable(); q2.processAllAvailable()
    stream_seconds = time.time() - t0
    weekly_df = spark.sql("select window.start as week, kind, count from weekly_arrivals order by week, kind").toPandas()
    q1.stop(); q2.stop()

    # ---- results
    A = pd.DataFrame(assigned, columns=["session_key", "kind", "session_time", "thread", "new_thread", "sim", "batch"])
    (out / "assignments").mkdir(exist_ok=True)
    A.to_parquet(out / "assignments" / "assignments.parquet", index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
    weekly_df.to_csv(out / "weekly_arrivals.csv", index=False)
    pd.DataFrame(log).to_csv(out / "batches.csv", index=False)

    qs = spark.read.parquet(str(pq / "question_sessions")).filter("is_evidence AND source = 's'")
    qn = spark.read.parquet(str(pq / "questions")).filter("source = 's' AND question_type = 'multi-session' AND NOT is_abstention")
    ev = qs.join(qn.select("question_id"), "question_id").select("question_id", "session_key").toPandas()
    spark.stop()

    thread_of = dict(zip(A.session_key, A.thread))
    pairs = [(a, b) for _, g in ev.groupby("question_id") for a, b in combinations(sorted(g.session_key), 2)
             if a in thread_of and b in thread_of]
    same = float(np.mean([thread_of[a] == thread_of[b] for a, b in pairs])) if pairs else None
    rng = np.random.default_rng(0)
    labels = A.thread.to_numpy()
    pos = {k: i for i, k in enumerate(A.session_key)}
    base = []
    for _ in range(200):
        p = rng.permutation(labels)
        base.append(np.mean([p[pos[a]] == p[pos[b]] for a, b in pairs]))
    sizes = A.thread.value_counts()
    matched = np.array([sizes[thread_of[a]] for a, b in pairs if thread_of[a] == thread_of[b]])
    report = {
        "sessions_streamed": len(A), "days": int(vectors.session_time.dt.date.nunique()),
        "micro_batches": len(log), "stream_seconds": round(stream_seconds, 1),
        "mean_batch_ms": round(float(np.mean([l["ms"] for l in log])), 1),
        "threshold": threshold,
        "threads": int(len(sizes)), "threads_2plus": int((sizes >= 2).sum()),
        "singletons_share": round(float((sizes == 1).mean()), 4),
        "largest_thread": int(sizes.max()), "largest_share": round(float(sizes.max() / len(A)), 4),
        "median_size_of_2plus": float(sizes[sizes >= 2].median()) if (sizes >= 2).any() else 0,
        "evidence_pairs": len(pairs), "evidence_pairs_same_thread": round(same, 4) if same is not None else None,
        "shuffled_labels_same_thread": round(float(np.mean(base)), 4),
        "matched_pairs_median_thread_size": float(np.median(matched)) if len(matched) else None,
        "matched_pairs_in_threads_up_to_20": int((matched <= 20).sum()),
    }
    (out / "stream_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
