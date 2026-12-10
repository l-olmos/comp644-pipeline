"""Session vectors for the streaming and ML steps.

Spark reads the Parquet messages and computes each message's cache key (SHA-1 of its text clipped to 2,000
characters, as chatscale's embedding cache does). The vectors come from that cache (bge-small); no model runs.
A session gets a vector (the mean of its user messages' vectors, normalized) only if all its user messages are
cached. Writes OUT/session_vectors.parquet: session_key, kind, session_time, n_user, vec (array<float>).

Also writes OUT/threshold.json: the 99th percentile of similarity between random pairs of sessions, a
label-free threshold for "similar enough to join a thread".

Usage: python prepare_vectors.py PARQUET_DIR CACHE_DIR OUT_DIR [--memory 4g]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
from ingest_spark import spark_session  # noqa: E402


def load_cache(cache_dir: Path):
    folder = cache_dir / "BAAI_bge-small-en-v1.5-c2000-v2"
    keys, vecs = [], []
    for p in sorted(folder.glob("chunk-*.npz")):
        with np.load(p, allow_pickle=False) as z:
            keys.extend(z["keys"].tolist()); vecs.append(z["vecs"].astype(np.float32))
    index = {k: i for i, k in enumerate(keys)}          # a repeated key keeps its last vector, as chatscale does
    return index, np.concatenate(vecs)


def user_message_rows(spark, pq: Path):
    """pandas rows (session_key, kind, turn_idx, key, session_time) for every user message; key = cache key."""
    from pyspark.sql import functions as F
    msgs = spark.read.parquet(str(pq / "messages")).filter("role = 'user'")
    clipped = F.substring("content", 1, 2000)
    text = F.when(F.length(F.trim(clipped)) == 0, F.lit("(empty)")).otherwise(clipped)
    keyed = (msgs.select("session_key", "kind", "turn_idx", F.substring(F.sha1(text), 1, 24).alias("key"))
             .join(spark.read.parquet(str(pq / "sessions")).select("session_key", "session_time"), "session_key"))
    return keyed.toPandas()


def main():
    pq, cache_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    memory = sys.argv[sys.argv.index("--memory") + 1] if "--memory" in sys.argv else "4g"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    spark = spark_session(memory)
    rows = user_message_rows(spark, pq)
    spark.stop()
    print(f"{len(rows):,} user messages read ({time.time() - t0:.0f} s)", flush=True)

    index, V = load_cache(cache_dir)
    rows["row"] = rows["key"].map(index)
    covered = rows.groupby("session_key")["row"].apply(lambda r: r.notna().all())
    keep = covered[covered].index
    sub = rows[rows["session_key"].isin(keep)].sort_values(["session_key", "turn_idx"])
    out_rows = []
    for sk, g in sub.groupby("session_key", sort=False):
        v = V[g["row"].astype(np.int64).to_numpy()].mean(0)
        v /= (np.linalg.norm(v) or 1.0)
        out_rows.append((sk, g["kind"].iloc[0], g["session_time"].iloc[0], len(g), v.astype(np.float32)))
    import pandas as pd
    df = pd.DataFrame(out_rows, columns=["session_key", "kind", "session_time", "n_user", "vec"])
    df["vec"] = df["vec"].apply(lambda v: v.tolist())
    df.to_parquet(out / "session_vectors.parquet", index=False, coerce_timestamps="us", allow_truncated_timestamps=True)

    X = np.stack([np.asarray(v, np.float32) for v in df["vec"]])
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(X), 200_000), rng.integers(0, len(X), 200_000)
    ok = a != b
    sims = np.sum(X[a[ok]] * X[b[ok]], axis=1)
    thr = {"rule": "99th percentile of cosine similarity between random session pairs",
           "threshold": round(float(np.quantile(sims, 0.99)), 4),
           "median_random_similarity": round(float(np.median(sims)), 4)}
    (out / "threshold.json").write_text(json.dumps(thr, indent=1))
    print(f"sessions: {rows.session_key.nunique():,} with user messages, {len(df):,} fully cached -> vectors; "
          f"threshold {thr['threshold']} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
