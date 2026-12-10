"""Machine learning (Spark MLlib): a link classifier that re-ranks candidate conversations, and KMeans threads.

Plan with predictions: project doc link-classifier-plan.md (fixed before running).

Seeds: evidence sessions of LongMemEval S's multi-session questions. Candidates: each seed's 50 nearest sessions
by centroid similarity. Label: candidate is evidence for the same question. Features: centroid similarity,
message-pair similarities, lexical overlap (Spark pandas UDF on the message text), sizes, rank; date gap only
in the separate "content + date" model. Never: ids, kind, is_evidence.
Models: LogisticRegression and GBTClassifier, 5-fold cross-validation grouped by question.

Usage: python link_classifier.py PARQUET_DIR VECTORS_DIR CACHE_DIR OUT_DIR [--memory 4g]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "ingest"))
sys.path.insert(0, str(HERE.parents[1] / "stream"))
from ingest_spark import spark_session        # noqa: E402
from prepare_vectors import load_cache, user_message_rows   # noqa: E402

TOP = 50
FOLDS = 5
CONTENT = ["cos_centroid", "pair_best3", "pair_max", "lexical", "log_n_seed", "log_n_cand", "rank_centroid"]
WITH_DATE = CONTENT + ["log_days_apart"]
STOP = set("""a about above after again all also am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here hers
him his how i i'd i'll i'm i've if in into is it it's its itself just like me more most my myself no nor not now of
off on once only or other our ours out over own same she should so some such than that that's the their theirs them
then there these they this those through to too under until up very was we were what when where which while who
whom why will with would you you're your yours yourself get got make want know really thanks thank please hi
hello""".split())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def recall_at(df, score, k=5):
    """Link R@5 after ordering each seed's candidates by `score`; mean over seeds, then over questions."""
    per_seed = []
    for (q, seed), g in df.groupby(["question_id", "seed"]):
        top = g.sort_values(score, ascending=False).head(k)
        per_seed.append((q, top["label"].sum() / g["n_targets"].iloc[0]))
    s = pd.DataFrame(per_seed, columns=["q", "r"])
    return round(float(s.groupby("q")["r"].mean().mean()), 4)


def main():
    pq, vec_dir, cache_dir, out = (Path(a) for a in sys.argv[1:5])
    memory = sys.argv[sys.argv.index("--memory") + 1] if "--memory" in sys.argv else "4g"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    spark = spark_session(memory)
    from pyspark.sql import functions as F
    from pyspark.sql.types import ArrayType, StringType

    # ---- sessions with vectors; per-session user message vectors
    sv = pd.read_parquet(vec_dir / "session_vectors.parquet")
    keys = sv["session_key"].tolist()
    pos = {k: i for i, k in enumerate(keys)}
    X = np.stack([np.asarray(v, np.float32) for v in sv["vec"]])
    times = pd.to_datetime(sv["session_time"]).to_numpy()
    rows = user_message_rows(spark, pq)
    rows = rows[rows["session_key"].isin(pos)].sort_values(["session_key", "turn_idx"])
    index, V = load_cache(cache_dir)
    rows["row"] = rows["key"].map(index).astype(np.int64)
    U = {k: V[g["row"].to_numpy()] for k, g in rows.groupby("session_key")}
    del V
    log(f"{len(keys):,} sessions with vectors")

    # ---- ground truth: evidence of multi-session questions (S)
    qn = spark.read.parquet(str(pq / "questions")).filter("source = 's' AND question_type = 'multi-session' AND NOT is_abstention")
    ev = (spark.read.parquet(str(pq / "question_sessions")).filter("source = 's' AND is_evidence")
          .join(qn.select("question_id"), "question_id").select("question_id", "session_key").toPandas())
    groups = {q: set(g.session_key) for q, g in ev.groupby("question_id")}
    missing = sum(k not in pos for k in ev.session_key)
    log(f"{len(groups)} multi-session questions, {len(ev)} evidence sessions ({missing} without a vector)")

    # ---- candidates and numpy features
    recs = []
    for q, members in groups.items():
        for seed in sorted(members):
            if seed not in pos:
                continue
            sims = X @ X[pos[seed]]
            sims[pos[seed]] = -np.inf
            top = np.argpartition(-sims, TOP)[:TOP]
            top = top[np.argsort(-sims[top])]
            S = U[seed]
            n_targets = len(members) - 1
            for r, c in enumerate(top):
                ck = keys[c]
                M = S @ U[ck].T
                best = M.max(1)
                b3 = np.sort(best)[::-1][:3].mean()
                days = abs((times[c] - times[pos[seed]]) / np.timedelta64(1, "D"))
                recs.append((q, seed, ck, int(ck in members), n_targets, float(sims[c]), float(b3),
                             float(M.max()), np.log1p(len(S)), np.log1p(len(U[ck])), r + 1, np.log1p(days)))
    pairs = pd.DataFrame(recs, columns=["question_id", "seed", "cand", "label", "n_targets", "cos_centroid",
                                        "pair_best3", "pair_max", "log_n_seed", "log_n_cand", "rank_centroid",
                                        "log_days_apart"])
    log(f"{len(pairs):,} candidate pairs, {int(pairs.label.sum())} positive; "
        f"targets inside the top {TOP}: {pairs.label.sum() / pairs.groupby('seed').n_targets.first().sum():.3f}")

    # ---- lexical overlap with a Spark pandas UDF on the message text
    words = (spark.read.parquet(str(pq / "messages")).filter("role = 'user'")
             .select("session_key", F.explode(F.split(F.lower("content"), r"[^a-z0-9']+")).alias("w"))
             .filter((F.length("w") >= 3) & (~F.col("w").isin(list(STOP))))
             .groupBy("session_key").agg(F.collect_set("w").alias("words")))

    @F.pandas_udf("double")
    def jaccard(a: pd.Series, b: pd.Series) -> pd.Series:
        out = []
        for x, y in zip(a, b):
            sx, sy = set(x if x is not None else []), set(y if y is not None else [])
            out.append(len(sx & sy) / len(sx | sy) if (sx or sy) else 0.0)
        return pd.Series(out)

    pdf = spark.createDataFrame(pairs[["seed", "cand"]].drop_duplicates())
    lex = (pdf.join(words.withColumnRenamed("session_key", "seed").withColumnRenamed("words", "ws"), "seed", "left")
           .join(words.withColumnRenamed("session_key", "cand").withColumnRenamed("words", "wc"), "cand", "left")
           .select("seed", "cand", jaccard("ws", "wc").alias("lexical")).toPandas())
    pairs = pairs.merge(lex, on=["seed", "cand"], how="left")
    log(f"lexical overlap computed with a pandas UDF ({time.time() - t0:.0f} s)")

    # ---- folds grouped by question
    qids = sorted(groups)
    rng = np.random.default_rng(0)
    fold_of = {q: i % FOLDS for i, q in enumerate(rng.permutation(qids))}
    pairs["fold"] = pairs["question_id"].map(fold_of)
    pos_w = (pairs.label == 0).sum() / max(pairs.label.sum(), 1)
    pairs["w"] = np.where(pairs.label == 1, pos_w, 1.0)

    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    from pyspark.ml.functions import vector_to_array

    sdf = spark.createDataFrame(pairs).cache()
    models = {
        "lr_content": (CONTENT, lambda: LogisticRegression(featuresCol="z", labelCol="label", weightCol="w",
                                                           maxIter=100, regParam=0.01)),
        "gbt_content": (CONTENT, lambda: GBTClassifier(featuresCol="z", labelCol="label", weightCol="w",
                                                       maxIter=60, maxDepth=4, seed=0)),
        "lr_content_date": (WITH_DATE, lambda: LogisticRegression(featuresCol="z", labelCol="label", weightCol="w",
                                                                  maxIter=100, regParam=0.01)),
    }
    preds, report = {}, {"pairs": len(pairs), "positives": int(pairs.label.sum()),
                         "seeds": int(pairs.seed.nunique()), "questions": len(groups),
                         "targets_in_top50": round(float(pairs.label.sum() /
                                                         pairs.groupby("seed").n_targets.first().sum()), 4),
                         "models": {}}
    ev_roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    ev_pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
    for name, (cols, make) in models.items():
        outs, coefs = [], []
        for f in range(FOLDS):
            train, test = sdf.filter(F.col("fold") != f), sdf.filter(F.col("fold") == f)
            pipe = Pipeline(stages=[VectorAssembler(inputCols=cols, outputCol="x"),
                                    StandardScaler(inputCol="x", outputCol="z", withMean=True), make()])
            m = pipe.fit(train)
            last = m.stages[-1]
            coefs.append(list(last.coefficients) if hasattr(last, "coefficients") else list(last.featureImportances))
            outs.append(m.transform(test).withColumn("p", vector_to_array("probability")[1])
                        .select("question_id", "seed", "cand", "label", "rawPrediction", "prediction", "p"))
        allp = outs[0]
        for o in outs[1:]:
            allp = allp.unionByName(o)
        allp = allp.cache()
        tp = allp.filter("prediction = 1 AND label = 1").count()
        fp = allp.filter("prediction = 1 AND label = 0").count()
        fn = allp.filter("prediction = 0 AND label = 1").count()
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        report["models"][name] = {
            "features": cols, "auc_roc": round(ev_roc.evaluate(allp), 4), "auc_pr": round(ev_pr.evaluate(allp), 4),
            "precision@0.5": round(prec, 4), "recall@0.5": round(rec, 4),
            "f1@0.5": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            ("mean_coefficients" if "lr" in name else "mean_importances"):
                dict(zip(cols, np.round(np.mean(coefs, 0), 3).tolist())),
        }
        preds[name] = allp.select("seed", "cand", "p").toPandas().rename(columns={"p": name})
        log(name, {k: v for k, v in report["models"][name].items() if k.startswith(("auc", "prec", "rec", "f1"))})

    for name, p in preds.items():
        pairs = pairs.merge(p, on=["seed", "cand"], how="left")
    # base rate for AUC-PR
    report["positive_rate"] = round(float(pairs.label.mean()), 4)
    report["link_R@5_top50"] = {s: recall_at(pairs, s) for s in
                                ["cos_centroid", "pair_best3", "lexical", *preds]}
    # paired comparison per question: LR vs pair_best3
    def per_q(score):
        r = []
        for (q, seed), g in pairs.groupby(["question_id", "seed"]):
            r.append((q, g.sort_values(score, ascending=False).head(5)["label"].sum() / g.n_targets.iloc[0]))
        return pd.DataFrame(r, columns=["q", "r"]).groupby("q")["r"].mean()
    d = (per_q("lr_content") - per_q("pair_best3")).to_numpy()
    flips = rng.choice([-1.0, 1.0], size=(10000, len(d)))
    p = float((np.sum(np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / 10001)
    report["lr_vs_pair_best3_R@5"] = {"diff": round(float(d.mean()), 4), "p": round(p, 4),
                                      "better_q": int((d > 0).sum()), "worse_q": int((d < 0).sum())}
    pairs.drop(columns=["w"]).to_csv(out / "pair_predictions.csv", index=False)

    # ---- KMeans threads on session vectors
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator
    from pyspark.ml.linalg import Vectors
    vdf = spark.createDataFrame([(k, Vectors.dense(x)) for k, x in zip(keys, X.astype(float))],
                                ["session_key", "features"]).cache()
    ev_pairs = [(a, b) for m in groups.values() for a in m for b in m if a < b and a in pos and b in pos]
    report["kmeans"] = {}
    for k in [500, 1000, 2000]:
        km = KMeans(k=k, seed=0, maxIter=30, distanceMeasure="cosine").fit(vdf)
        lab = km.transform(vdf).select("session_key", "prediction").toPandas()
        sil = ClusteringEvaluator(distanceMeasure="cosine").evaluate(km.transform(vdf))
        c = dict(zip(lab.session_key, lab.prediction))
        sizes = lab.prediction.value_counts()
        same = [c[a] == c[b] for a, b in ev_pairs]
        matched = np.array([sizes[c[a]] for (a, b), s in zip(ev_pairs, same) if s])
        perm = [np.mean([pp[pos[a]] == pp[pos[b]] for a, b in ev_pairs])
                for pp in (rng.permutation(lab.set_index("session_key").loc[keys].prediction.to_numpy())
                           for _ in range(100))]
        report["kmeans"][k] = {"silhouette_cosine": round(sil, 4), "largest_share": round(float(sizes.max() / len(keys)), 4),
                               "median_cluster_size": float(sizes.median()),
                               "linked_pairs_same_cluster": round(float(np.mean(same)), 4),
                               "shuffled": round(float(np.mean(perm)), 4),
                               "matched_pairs_median_cluster_size": float(np.median(matched)) if len(matched) else None}
        log(f"KMeans k={k}", report["kmeans"][k])
    spark.stop()
    report["seconds"] = round(time.time() - t0, 1)
    (out / "ml_report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
