"""Link classifier v2: rare words (Spark MLlib TF-IDF), shared names/numbers, a two-signal candidate pool,
and two evaluation conditions. Plan: project doc rare-words-plan.md (fixed before running).

Conditions:
  many    all sessions with vectors (many simulated people, as in v1)
  one     per question: its own evidence sessions + generic chats only (ShareGPT/UltraChat)

Usage: python link_classifier_v2.py PARQUET_DIR VECTORS_DIR CACHE_DIR OUT_DIR [--memory 4g]
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "ingest"))
sys.path.insert(0, str(HERE.parents[1] / "stream"))
sys.path.insert(0, str(HERE.parent))
from ingest_spark import spark_session                       # noqa: E402
from prepare_vectors import load_cache, user_message_rows     # noqa: E402
from link_classifier import STOP                              # noqa: E402

TOP = 50
FOLDS = 5
V1 = ["cos_centroid", "pair_best3", "pair_max", "lexical", "log_n_seed", "log_n_cand", "rank_centroid"]
V2 = V1 + ["tfidf_cos", "rare_shared", "entity_shared"]
SINGLE = ["cos_centroid", "pair_best3", "lexical", "tfidf_cos", "rare_shared", "entity_shared"]
GENERIC = ("sharegpt", "ultrachat")
CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z'&-]+\b")
NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def recall5(df, score):
    r = [(q, g.nlargest(5, score)["label"].sum() / g["n_targets"].iloc[0])
         for (q, s), g in df.groupby(["question_id", "seed"])]
    return pd.DataFrame(r, columns=["q", "r"]).groupby("q")["r"].mean()


def sign_flip(d, rng):
    flips = rng.choice([-1.0, 1.0], size=(10000, len(d)))
    return float((np.sum(np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / 10001)


def main():
    pq, vec_dir, cache_dir, out = (Path(a) for a in sys.argv[1:5])
    memory = sys.argv[sys.argv.index("--memory") + 1] if "--memory" in sys.argv else "4g"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    spark = spark_session(memory)
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import IDF, CountVectorizer, RegexTokenizer, StopWordsRemover
    from pyspark.sql import functions as F

    sv = pd.read_parquet(vec_dir / "session_vectors.parquet")
    keys = sv["session_key"].tolist()
    pos = {k: i for i, k in enumerate(keys)}
    kind = dict(zip(sv.session_key, sv.kind))
    X = np.stack([np.asarray(v, np.float32) for v in sv["vec"]])

    rows = user_message_rows(spark, pq)
    rows = rows[rows["session_key"].isin(pos)].sort_values(["session_key", "turn_idx"])
    index, V = load_cache(cache_dir)
    rows["row"] = rows["key"].map(index).astype(np.int64)
    U = {k: V[g["row"].to_numpy()] for k, g in rows.groupby("session_key")}
    del V

    # ---- Spark: TF-IDF over each session's user text, and names/numbers with a pandas UDF
    keys_df = spark.createDataFrame(pd.DataFrame({"session_key": keys}))
    user = (spark.read.parquet(str(pq / "messages")).filter("role = 'user'")
            .join(F.broadcast(keys_df), "session_key"))
    docs = user.groupBy("session_key").agg(F.concat_ws(" ", F.collect_list("content")).alias("text"))
    stop = sorted(set(StopWordsRemover.loadDefaultStopWords("english")) | STOP)
    pipe = Pipeline(stages=[
        RegexTokenizer(inputCol="text", outputCol="tok", pattern=r"[^a-z0-9']+", minTokenLength=3, toLowercase=True),
        StopWordsRemover(inputCol="tok", outputCol="words", stopWords=stop),
        CountVectorizer(inputCol="words", outputCol="tf", minDF=2.0, vocabSize=1 << 18),
        IDF(inputCol="tf", outputCol="tfidf")])
    model = pipe.fit(docs)
    idf = np.asarray(model.stages[-1].idf.toArray(), np.float64)

    @F.pandas_udf("array<string>")
    def entities(texts: pd.Series) -> pd.Series:
        out = []
        for t in texts:
            caps = {m.group(0).lower() for m in CAP.finditer(t or "")} - {"i", "i'm", "i've", "i'd", "i'll"}
            nums = {n.replace(",", "") for n in NUM.findall(t or "") if len(n.strip("$")) >= 2}
            out.append(sorted(caps | nums))
        return pd.Series(out)

    ents = (user.select("session_key", entities("content").alias("e"))
            .select("session_key", F.explode("e").alias("e")).groupBy("session_key")
            .agg(F.collect_set("e").alias("ents")))
    feats = (model.transform(docs).select("session_key", "tf", "tfidf").join(ents, "session_key", "left")
             .toPandas())
    log(f"TF-IDF vocabulary {len(idf):,} words; entities extracted ({time.time() - t0:.0f} s)")

    n, dv = len(keys), len(idf)
    def to_csr(col, binary=False):
        r, c, v = [], [], []
        for k, vec in zip(feats.session_key, feats[col]):
            i = pos[k]
            r.extend([i] * len(vec.indices)); c.extend(vec.indices.tolist())
            v.extend([1.0] * len(vec.indices) if binary else vec.values.tolist())
        return sparse.csr_matrix((v, (r, c)), shape=(n, dv))
    T = to_csr("tfidf")
    T = sparse.diags(1 / np.maximum(np.sqrt(T.multiply(T).sum(1)).A1, 1e-12)) @ T
    B = to_csr("tf", binary=True)
    bsize = np.asarray(B.sum(1)).ravel()
    E = {k: set(e) if e is not None else set() for k, e in zip(feats.session_key, feats.ents)}

    # ---- ground truth
    qn = spark.read.parquet(str(pq / "questions")).filter(
        "source = 's' AND question_type = 'multi-session' AND NOT is_abstention")
    ev = (spark.read.parquet(str(pq / "question_sessions")).filter("source = 's' AND is_evidence")
          .join(qn.select("question_id"), "question_id").select("question_id", "session_key").toPandas())
    groups = {q: sorted(set(g.session_key) & set(pos)) for q, g in ev.groupby("question_id")}
    generic = np.array([i for i, k in enumerate(keys) if kind[k] in GENERIC])

    def build(condition):
        recs = []
        for q, members in groups.items():
            uni = (np.arange(n) if condition == "many"
                   else np.concatenate([generic, [pos[m] for m in members]]))
            Xu, Tu = X[uni], T[uni]
            for seed in members:
                si = pos[seed]
                cs = Xu @ X[si]
                ts = (Tu @ T[si].T).toarray().ravel()
                self_ = np.where(uni == si)[0]
                cs[self_], ts[self_] = -np.inf, -np.inf
                rank_c = np.empty(len(uni), np.int64); rank_c[np.argsort(-cs)] = np.arange(1, len(uni) + 1)
                pool = np.union1d(np.argpartition(-cs, TOP)[:TOP], np.argpartition(-ts, TOP)[:TOP])
                S = U[seed]
                bs = B[si]
                inter = (B[uni[pool]] @ bs.T).toarray().ravel()
                rare = (B[uni[pool]].multiply(bs)) @ idf
                for j, p in enumerate(pool):
                    c = uni[p]; ck = keys[c]
                    M = S @ U[ck].T
                    best = M.max(1)
                    union = bsize[si] + bsize[c] - inter[j]
                    recs.append((q, seed, ck, int(ck in members), len(members) - 1,
                                 float(cs[p]), float(np.sort(best)[::-1][:3].mean()), float(M.max()),
                                 float(inter[j] / union) if union else 0.0,
                                 np.log1p(len(S)), np.log1p(len(U[ck])), int(rank_c[p]),
                                 float(ts[p]), float(rare[j]), len(E.get(seed, set()) & E.get(ck, set()))))
        return pd.DataFrame(recs, columns=["question_id", "seed", "cand", "label", "n_targets", "cos_centroid",
                                           "pair_best3", "pair_max", "lexical", "log_n_seed", "log_n_cand",
                                           "rank_centroid", "tfidf_cos", "rare_shared", "entity_shared"])

    from pyspark.ml.classification import GBTClassifier, LogisticRegression
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    from pyspark.ml.functions import vector_to_array

    rng = np.random.default_rng(0)
    fold_of = {q: i % FOLDS for i, q in enumerate(rng.permutation(sorted(groups)))}
    report = {"sessions": n, "vocabulary": dv, "conditions": {}}
    for cond in ["many", "one"]:
        pairs = build(cond)
        pairs["fold"] = pairs.question_id.map(fold_of)
        pw = (pairs.label == 0).sum() / max(pairs.label.sum(), 1)
        pairs["w"] = np.where(pairs.label == 1, pw, 1.0)
        in_pool = pairs.label.sum() / pairs.groupby("seed").n_targets.first().sum()
        in_v1 = pairs[pairs.rank_centroid <= TOP].label.sum() / pairs.groupby("seed").n_targets.first().sum()
        log(f"[{cond}] {len(pairs):,} pairs, {int(pairs.label.sum())} positive; targets in pool {in_pool:.3f} "
            f"(centroid top 50 alone {in_v1:.3f})")
        sdf = spark.createDataFrame(pairs).cache()
        ev_roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
        ev_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
        res = {"pairs": len(pairs), "positives": int(pairs.label.sum()),
               "targets_in_pool": round(float(in_pool), 4), "targets_in_centroid_top50": round(float(in_v1), 4),
               "models": {}}
        specs = {"lr_v1": (V1, "lr"), "gbt_v1": (V1, "gbt"), "lr_v2": (V2, "lr"), "gbt_v2": (V2, "gbt")}
        for name, (cols, kind_m) in specs.items():
            outs, coefs = [], []
            for f in range(FOLDS):
                clf = (LogisticRegression(featuresCol="z", labelCol="label", weightCol="w", maxIter=100, regParam=0.01)
                       if kind_m == "lr" else
                       GBTClassifier(featuresCol="z", labelCol="label", weightCol="w", maxIter=60, maxDepth=4, seed=0))
                m = Pipeline(stages=[VectorAssembler(inputCols=cols, outputCol="x"),
                                     StandardScaler(inputCol="x", outputCol="z", withMean=True), clf]
                             ).fit(sdf.filter(F.col("fold") != f))
                last = m.stages[-1]
                coefs.append(list(last.coefficients) if kind_m == "lr" else list(last.featureImportances))
                outs.append(m.transform(sdf.filter(F.col("fold") == f))
                            .withColumn("p", vector_to_array("probability")[1])
                            .select("seed", "cand", "label", "rawPrediction", "p"))
            allp = outs[0]
            for o in outs[1:]:
                allp = allp.unionByName(o)
            allp = allp.cache()
            res["models"][name] = {"auc_roc": round(ev_roc.evaluate(allp), 4), "auc_pr": round(ev_pr.evaluate(allp), 4),
                                   ("coefficients" if kind_m == "lr" else "importances"):
                                       dict(zip(cols, np.round(np.mean(coefs, 0), 3).tolist()))}
            pairs = pairs.merge(allp.select("seed", "cand", "p").toPandas().rename(columns={"p": name}),
                                on=["seed", "cand"], how="left")
        r5 = {s: recall5(pairs, s) for s in SINGLE + list(specs)}
        res["link_R@5"] = {s: round(float(v.mean()), 4) for s, v in r5.items()}
        best_single = max(SINGLE, key=lambda s: r5[s].mean())
        best_model = max(["lr_v2", "gbt_v2"], key=lambda s: r5[s].mean())
        d = (r5[best_model] - r5[best_single]).to_numpy()
        res["test"] = {"best_v2_model": best_model, "best_single": best_single, "diff_R@5": round(float(d.mean()), 4),
                       "p": round(sign_flip(d, rng), 4), "better_q": int((d > 0).sum()), "worse_q": int((d < 0).sum())}
        report["conditions"][cond] = res
        pairs.drop(columns=["w"]).to_csv(out / f"pairs_v2_{cond}.csv", index=False)
        log(f"[{cond}] R@5", res["link_R@5"])
        log(f"[{cond}] AUC", {k: (v["auc_roc"], v["auc_pr"]) for k, v in res["models"].items()})
        log(f"[{cond}] test", res["test"])
        sdf.unpersist()
    spark.stop()
    report["seconds"] = round(time.time() - t0, 1)
    (out / "ml_v2_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
