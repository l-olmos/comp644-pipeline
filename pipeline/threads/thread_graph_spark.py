"""Spark stage of the thread-links plan (exploratory, rule fixed before running).

One archive at 100K: the shared filler sessions plus all multi-session questions' evidence sessions.
Edge when two sessions are each in the other's top 5 by B centroid-user (mutual top 5).
Threads = connected components, found in PySpark with DataFrame label propagation (no GraphFrames).
Checked against a plain union-find. Baseline: the same number of edges placed at random.

Usage: python thread_graph_spark.py DATA.json CACHE_DIR OUT_DIR
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

import thread_links as T

K = 5


def mutual_topk_edges(X, k=K, chunk=1000):
    n = len(X)
    top = np.zeros((n, k), np.int64)
    for i in range(0, n, chunk):
        S = X[i:i + chunk] @ X.T
        for r in range(S.shape[0]):
            S[r, i + r] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        top[i:i + chunk] = part
    nbr = [set(row.tolist()) for row in top]
    return sorted({(min(a, b), max(a, b)) for a in range(n) for b in nbr[a] if a in nbr[b]})


def union_find(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def spark_components(spark, n, edges):
    from pyspark.sql import functions as F
    e = spark.createDataFrame(edges, ["a", "b"])
    e = e.union(e.select(F.col("b").alias("a"), F.col("a").alias("b"))).cache()
    labels = spark.range(n).select(F.col("id").alias("v"), F.col("id").alias("label")).cache()
    it = 0
    while True:
        it += 1
        nb = (e.join(labels, e.b == labels.v).groupBy(e.a.alias("v")).agg(F.min("label").alias("nl")))
        new = (labels.join(nb, "v", "left")
               .select("v", F.least("label", F.coalesce("nl", "label")).alias("label"))).localCheckpoint()
        changed = new.join(labels.withColumnRenamed("label", "old"), "v").filter("label != old").count()
        labels.unpersist()
        labels = new.cache()
        if changed == 0:
            break
    return labels, it


def describe(comp, ev_pairs):
    sizes = np.bincount(np.unique(comp, return_inverse=True)[1])
    multi = sizes[sizes >= 2]
    same = [comp[a] == comp[b] for a, b in ev_pairs]
    where = [int(sizes[np.unique(comp, return_inverse=True)[1][a]]) for (a, b), s in zip(ev_pairs, same) if s]
    return {
        "threads_2plus": int(len(multi)),
        "sessions_in_threads": int(multi.sum()),
        "largest_thread": int(sizes.max()),
        "largest_share": round(float(sizes.max() / len(comp)), 4),
        "median_thread_size": float(np.median(multi)) if len(multi) else 0.0,
        "evidence_pairs": len(ev_pairs),
        "evidence_pairs_same_thread": round(float(np.mean(same)), 4),
        "median_size_of_their_thread": float(np.median(where)) if where else None,
    }


def main():
    data, cache_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pool = T.load_pool([data])
    cache = T.EmbedCache(cache_dir, "BAAI/bge-small-en-v1.5-c2000")
    ms = [q for q in pool.questions if q.qtype == "multi-session"]
    H = T.build_all(pool, ms, [100000], 0, "shared")
    order = T.filler_order(pool, ms[0], 0, "shared")
    L = max(len(H[q.qid][100000]) - len(q.evidence_keys) for q in ms)
    evidence = sorted({k for q in ms for k in q.evidence_keys})
    keys = order[:L] + evidence
    st = T.Store(pool, keys, cache)
    del cache
    keys = [k for k in keys if len(st.user_vec[k])]           # a session with no user message can't be linked
    idx = {k: i for i, k in enumerate(keys)}
    X = np.stack([st.cent_user[k] for k in keys])
    T.log(f"archive: {len(keys):,} sessions ({L:,} filler + {len(evidence)} evidence)")

    edges = mutual_topk_edges(X)
    T.log(f"mutual top-{K} edges: {len(edges):,} ({time.time() - t0:.0f} s)")
    ev_pairs = [(idx[a], idx[b]) for q in ms for a, b in combinations(q.evidence_keys, 2) if a in idx and b in idx]

    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[2]").appName("thread-graph")
             .config("spark.driver.memory", "2g").config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t1 = time.time()
    labels, iters = spark_components(spark, len(keys), edges)
    lab = labels.toPandas().sort_values("v")
    comp_spark = lab["label"].to_numpy()
    T.log(f"Spark components: {iters} rounds, {time.time() - t1:.0f} s")

    # thread size table in Spark (what a report would aggregate)
    from pyspark.sql import functions as F
    size_hist = (labels.groupBy("label").count().groupBy("count").agg(F.count("*").alias("threads"))
                 .orderBy("count").toPandas())
    spark.stop()

    comp_uf = union_find(len(keys), edges)
    same_partition = bool(np.all(np.unique(comp_spark, return_inverse=True)[1] ==
                                 np.unique(comp_uf, return_inverse=True)[1]))
    T.log(f"Spark matches union-find: {same_partition}")

    res = {"archive_sessions": len(keys), "edges": len(edges), "spark_rounds": iters,
           "spark_matches_union_find": same_partition, "mutual_top5": describe(comp_spark, ev_pairs)}
    rng = np.random.default_rng(0)
    rand = []
    for r in range(5):
        a = rng.integers(0, len(keys), len(edges)); b = rng.integers(0, len(keys), len(edges))
        rand.append(describe(union_find(len(keys), [(x, y) for x, y in zip(a, b) if x != y]), ev_pairs))
    res["random_edges_mean"] = {k: round(float(np.mean([d[k] for d in rand if d[k] is not None])), 4)
                                for k in rand[0]}
    res["thread_size_histogram"] = size_hist.to_dict("records")
    res["seconds"] = round(time.time() - t0, 1)
    (out / "thread_graph.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "thread_size_histogram"}, indent=1))


if __name__ == "__main__":
    main()
