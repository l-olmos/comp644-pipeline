"""Ingestion & storage: LongMemEval landing JSON Lines -> Parquet tables (PySpark, local mode).

Input: one or more landing files made by to_jsonl.py, each given as NAME=PATH (e.g. s=data/landing/s.jsonl).
Output under OUT/: questions/, question_sessions/, sessions/, messages/ (Parquet) and ingest_report.json.

Design (see docs/schema.md):
- Explicit schema; nothing inferred.
- The same chat session appears in many questions' histories (and in both S and M). Sessions are stored once.
  A session is identified by its id plus a hash of its content: an id reused with different content gets the
  key "<id>#<hash10>", otherwise the key is the id. Window functions pick one canonical copy per key and count
  how many questions use it.
- questions and question_sessions are partitioned by source; sessions and messages by kind (evidence,
  simulated personal chat, ShareGPT, UltraChat), the main filter for later jobs.

Usage: python ingest_spark.py OUT NAME=PATH [NAME=PATH ...] [--memory 4g]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def spark_session(memory: str):
    import warnings
    warnings.filterwarnings("ignore", module="pyspark")
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[*]").appName("ingest")
             .config("spark.driver.memory", memory)
             .config("spark.sql.shuffle.partitions", "32")
             .config("spark.sql.ansi.enabled", "false")
             .config("spark.sql.files.maxPartitionBytes", str(64 << 20))
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def schema():
    from pyspark.sql.types import ArrayType, BooleanType, StringType, StructField, StructType
    turn = StructType([StructField("role", StringType()), StructField("content", StringType()),
                       StructField("has_answer", BooleanType())])
    return StructType([
        StructField("question_id", StringType()), StructField("question_type", StringType()),
        StructField("question", StringType()), StructField("answer", StringType()),
        StructField("question_date", StringType()),
        StructField("haystack_session_ids", ArrayType(StringType())),
        StructField("haystack_dates", ArrayType(StringType())),
        StructField("haystack_sessions", ArrayType(ArrayType(turn))),
        StructField("answer_session_ids", ArrayType(StringType())),
    ])


def parse_date(col):
    """'2023/05/20 (Sat) 02:21' -> timestamp (null if it doesn't parse)."""
    from pyspark.sql import functions as F
    return F.to_timestamp(F.regexp_replace(col, r"\s*\([A-Za-z]+\)\s*", " "), "yyyy/MM/dd HH:mm")


def kind_of(col):
    from pyspark.sql import functions as F
    c = F.lower(col)
    return (F.when(c.startswith("answer"), "evidence").when(c.startswith("sharegpt"), "sharegpt")
            .when(c.startswith("ultrachat"), "ultrachat").otherwise("personal"))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    memory = sys.argv[sys.argv.index("--memory") + 1] if "--memory" in sys.argv else "4g"
    if "--memory" in sys.argv:
        args.remove(memory)
    out, sources = Path(args[0]), [a.split("=", 1) for a in args[1:]]
    if not sources:
        raise SystemExit(__doc__)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    spark = spark_session(memory)
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    raw = None
    for name, path in sources:
        df = spark.read.schema(schema()).json(path).withColumn("source", F.lit(name))
        raw = df if raw is None else raw.unionByName(df)

    questions = raw.select(
        "source", "question_id", "question_type", "question", "answer",
        parse_date(F.col("question_date")).alias("question_time"),
        F.col("question_id").endswith("_abs").alias("is_abstention"),
        F.size("haystack_session_ids").alias("n_sessions"),
        F.size("answer_session_ids").alias("n_evidence_sessions"))

    # one row per (question, session in its history); arrays zipped by position
    qs = (raw.select("source", "question_id", "answer_session_ids",
                     F.posexplode(F.arrays_zip("haystack_session_ids", "haystack_dates", "haystack_sessions"))
                     .alias("pos", "h"))
          .select("source", "question_id", "pos",
                  F.col("h.haystack_session_ids").alias("session_id"),
                  F.col("h.haystack_dates").alias("date_str"),
                  F.col("h.haystack_sessions").alias("turns"),
                  F.array_contains("answer_session_ids", F.col("h.haystack_session_ids")).alias("is_evidence"))
          .withColumn("signature", F.sha2(F.to_json("turns"), 256))
          .withColumn("session_time", parse_date(F.col("date_str"))))

    # window 1: does this id occur with more than one content? -> key
    by_id = Window.partitionBy("session_id")
    qs = (qs.withColumn("n_versions", F.size(F.collect_set("signature").over(by_id)))
          .withColumn("session_key", F.when(F.col("n_versions") > 1,
                                            F.concat_ws("#", "session_id", F.substring("signature", 1, 10)))
                      .otherwise(F.col("session_id"))))
    qs = qs.persist()

    # a session's date belongs to its use: the same session can carry different dates in different questions
    question_sessions = qs.select("source", "question_id", "pos", "session_key", "is_evidence",
                                  "date_str", "session_time")

    # window 2: one canonical copy per key, plus how many questions use it
    by_key = Window.partitionBy("session_key")
    first = Window.partitionBy("session_key").orderBy("source", "question_id", "pos")
    sessions_full = (qs.withColumn("rn", F.row_number().over(first))
                     .withColumn("n_question_uses", F.count("*").over(by_key))
                     .withColumn("any_evidence", F.max(F.col("is_evidence").cast("int")).over(by_key))
                     .withColumn("first_time", F.min("session_time").over(by_key))
                     .withColumn("n_dates", F.size(F.collect_set("date_str").over(by_key)))
                     .filter("rn = 1")
                     .select("session_key", "session_id", "turns", "n_versions", "n_question_uses",
                             F.col("first_time").alias("session_time"), "n_dates",
                             F.col("any_evidence").cast("boolean").alias("is_evidence"),
                             kind_of(F.col("session_id")).alias("kind"))
                     .withColumn("n_messages", F.size("turns")))
    sessions_full = sessions_full.persist()

    sessions = sessions_full.drop("turns")
    messages = (sessions_full.select("session_key", "kind", F.posexplode("turns").alias("turn_idx", "t"))
                .select("session_key", "kind", "turn_idx",
                        F.col("t.role").alias("role"),
                        F.coalesce(F.col("t.content"), F.lit("")).alias("content"),
                        F.coalesce(F.col("t.has_answer"), F.lit(False)).alias("has_answer"))
                .withColumn("n_chars", F.length("content"))
                .withColumn("n_words", F.when(F.length(F.trim("content")) > 0,
                                              F.size(F.split(F.trim("content"), r"\s+"))).otherwise(0)))

    timings = {}

    def write(df, name, parts):
        t = time.time()
        w = df.write.mode("overwrite")
        if parts:
            w = w.partitionBy(*parts)
        w.parquet(str(out / name))
        timings[name] = round(time.time() - t, 1)
        print(f"  wrote {name} ({timings[name]} s)", flush=True)

    write(questions, "questions", ["source"])
    write(question_sessions, "question_sessions", ["source"])
    write(sessions, "sessions", ["kind"])
    write(messages.repartition(16, "session_key").sortWithinPartitions("session_key", "turn_idx"),
          "messages", ["kind"])

    # report, read back from Parquet
    P = {n: spark.read.parquet(str(out / n)) for n in ["questions", "question_sessions", "sessions", "messages"]}
    rep = {
        "sources": {n: {"path": p, "bytes": Path(p).stat().st_size} for n, p in sources},
        "rows": {n: P[n].count() for n in P},
        "questions_by_source": {r["source"]: r["count"] for r in P["questions"].groupBy("source").count().collect()},
        "sessions_by_kind": {r["kind"]: r["count"] for r in P["sessions"].groupBy("kind").count().collect()},
        "messages_by_role": {r["role"]: r["count"] for r in P["messages"].groupBy("role").count().collect()},
        "ids_with_several_contents": P["sessions"].filter("n_versions > 1").select("session_id").distinct().count(),
        "unparsed_session_dates": P["question_sessions"].filter("session_time IS NULL").count(),
        "sessions_with_several_dates": P["sessions"].filter("n_dates > 1").count(),
        "empty_messages": P["messages"].filter("n_words = 0").count(),
        "words": P["messages"].agg(F.sum("n_words")).first()[0],
        "parquet_bytes": {n: sum(f.stat().st_size for f in (out / n).rglob("*.parquet")) for n in P},
        "write_seconds": timings,
        "total_seconds": round(time.time() - t0, 1),
    }
    (out / "ingest_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    spark.stop()


if __name__ == "__main__":
    main()
