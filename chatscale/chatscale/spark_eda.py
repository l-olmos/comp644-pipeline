"""PySpark stage: load, clean, join and explore the data, and analyze run results.

Two entry points:

prepare_and_explore(data, extractions, out)
    Reads the LongMemEval JSON with Spark, flattens it into question, session and
    message tables, cleans it (parses dates, trims text, flags empty messages,
    detects session ids reused with different content), joins the published
    summaries and facts onto the sessions to measure coverage, writes the cleaned
    tables as Parquet, and saves summary tables (CSV) and charts (PNG).

analyze_results(run_dir, out)
    Reads a run's per_question.jsonl with Spark and aggregates recall by archive
    size, storage format and question type.

Spark runs in local mode, so no cluster is needed. The heavy GPU work (embedding)
stays in chatscale's run step; Spark handles the data engineering and analysis
around it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# Palette (validated categorical slots 1-4, light mode) and text inks.
FORMAT_COLORS = {"raw": "#2a78d6", "summary": "#eb6834", "facts": "#1baf7a", "hybrid": "#eda100"}
FORMAT_MARKERS = {"raw": "o", "summary": "s", "facts": "^", "hybrid": "D"}
ROLE_COLORS = {"user": "#2a78d6", "assistant": "#eb6834"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def spark_session(memory: str = "6g", app: str = "chatscale"):
    import warnings
    warnings.filterwarnings("ignore", module="pyspark")      # pandas/arrow version notices
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[*]").appName(app)
             .config("spark.driver.memory", memory)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.sql.ansi.enabled", "false")       # unparseable dates become null, not errors
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _schema():
    from pyspark.sql.types import ArrayType, BooleanType, StringType, StructField, StructType
    turn = StructType([StructField("role", StringType()), StructField("content", StringType()),
                       StructField("has_answer", BooleanType())])
    return StructType([
        StructField("question_id", StringType()), StructField("question_type", StringType()),
        StructField("question", StringType()), StructField("question_date", StringType()),
        StructField("haystack_session_ids", ArrayType(StringType())),
        StructField("haystack_dates", ArrayType(StringType())),
        StructField("haystack_sessions", ArrayType(ArrayType(turn))),
        StructField("answer_session_ids", ArrayType(StringType())),
    ])


def _parse_date(col):
    """'2023/05/20 (Sat) 02:21' -> timestamp (null if it doesn't parse)."""
    from pyspark.sql import functions as F
    return F.to_timestamp(F.regexp_replace(col, r"\s*\([A-Za-z]+\)\s*", " "), "yyyy/MM/dd HH:mm")


def load_tables(spark, data_path: str):
    """Return (questions, question_sessions, sessions, messages) DataFrames."""
    from pyspark.sql import functions as F
    raw = spark.read.schema(_schema()).option("multiLine", True).json(data_path)

    questions = raw.select(
        "question_id", "question_type", "question",
        _parse_date(F.col("question_date")).alias("question_time"),
        F.col("question_id").endswith("_abs").alias("is_abstention"),
        F.size("haystack_session_ids").alias("n_sessions"),
        F.size("answer_session_ids").alias("n_evidence_sessions"),
    )

    # one row per (question, session in its history)
    qs = (raw.select("question_id", "question_type", "answer_session_ids", "haystack_dates", "haystack_sessions",
                     F.posexplode("haystack_session_ids").alias("pos", "session_id"))
          .withColumn("date_str", F.expr("element_at(haystack_dates, pos + 1)"))
          .withColumn("turns", F.expr("element_at(haystack_sessions, pos + 1)"))
          .withColumn("is_evidence", F.array_contains("answer_session_ids", F.col("session_id")))
          .withColumn("signature", F.sha2(F.to_json("turns"), 256))
          .drop("haystack_dates", "haystack_sessions", "answer_session_ids"))
    question_sessions = qs.select("question_id", "question_type", "session_id", "pos", "is_evidence", "signature")

    # one row per distinct session id; flag ids that appear with different content
    sessions = (qs.groupBy("session_id")
                .agg(F.first("turns").alias("turns"), F.first("date_str").alias("date_str"),
                     F.max(F.col("is_evidence").cast("int")).cast("boolean").alias("is_evidence"),
                     F.countDistinct("signature").alias("n_versions"),
                     F.count("*").alias("n_question_uses"))
                .withColumn("session_time", _parse_date(F.col("date_str")))
                .withColumn("n_messages", F.size("turns")))

    messages = (sessions.select("session_id", "is_evidence", F.posexplode("turns").alias("turn_idx", "t"))
                .select("session_id", "is_evidence", "turn_idx",
                        F.col("t.role").alias("role"),
                        F.trim(F.coalesce(F.col("t.content"), F.lit(""))).alias("content"),
                        F.coalesce(F.col("t.has_answer"), F.lit(False)).alias("has_answer"))
                .withColumn("n_chars", F.length("content"))
                .withColumn("n_words", F.when(F.col("n_chars") > 0, F.size(F.split("content", r"\s+"))).otherwise(0))
                .withColumn("is_empty", F.col("n_chars") == 0))
    return questions, question_sessions, sessions.drop("turns"), messages


def _load_extractions(spark, ext_dir: str):
    from pyspark.sql import functions as F
    summ = (spark.read.json(os.path.join(ext_dir, "summaries.jsonl"))
            .select(F.col("session").alias("session_id"),
                    F.coalesce(F.col("missing"), F.lit(False)).alias("summary_missing"),
                    F.length(F.coalesce("summary", F.lit(""))).alias("summary_chars")))
    facts = (spark.read.json(os.path.join(ext_dir, "facts.jsonl"))
             .select(F.col("session").alias("session_id"),
                     F.coalesce(F.col("missing"), F.lit(False)).alias("facts_missing"),
                     F.size(F.coalesce("facts", F.array())).alias("n_facts")))
    return summ, facts


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)


def _fig(w=7.5, h=4.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(SURFACE)
    return plt, fig, ax


def prepare_and_explore(data_path: str, out_dir: str, ext_dir: str | None = None,
                        write_parquet: bool = True, log=print) -> dict:
    from pyspark.sql import functions as F
    import numpy as np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spark = spark_session()
    log(f"Spark {spark.version}, local mode")
    questions, question_sessions, sessions, messages = load_tables(spark, data_path)
    questions.cache(); sessions.cache(); messages.cache(); question_sessions.cache()

    # ---- overview
    n_q = questions.count()
    n_abs = questions.filter("is_abstention").count()
    m = messages.agg(F.count("*").alias("messages"),
                     F.sum(F.when(F.col("role") == "user", 1).otherwise(0)).alias("user_messages"),
                     F.sum(F.when(F.col("role") == "assistant", 1).otherwise(0)).alias("assistant_messages"),
                     F.sum(F.col("is_empty").cast("int")).alias("empty_messages"),
                     F.sum(F.col("has_answer").cast("int")).alias("evidence_messages"),
                     F.sum("n_words").alias("words")).first().asDict()
    s = sessions.agg(F.count("*").alias("distinct_session_ids"),
                     F.sum(F.col("is_evidence").cast("int")).alias("evidence_sessions"),
                     F.sum(F.when(F.col("n_versions") > 1, 1).otherwise(0)).alias("ids_with_conflicting_content"),
                     F.sum(F.col("session_time").isNull().cast("int")).alias("unparsed_dates"),
                     F.min("session_time").alias("first_date"), F.max("session_time").alias("last_date")).first().asDict()
    overview = {"questions": n_q, "answerable_questions": n_q - n_abs, "abstention_questions": n_abs,
                "question_session_pairs": question_sessions.count(), **s, **m}
    overview = {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in overview.items()}
    log("\n== Overview ==")
    for k, v in overview.items():
        log(f"  {k:30s} {v:,}" if isinstance(v, int) else f"  {k:30s} {v}")

    log("\n== Answerable questions by type ==")
    qtypes = (questions.filter(~F.col("is_abstention")).groupBy("question_type").count()
              .orderBy(F.desc("count")))
    qtypes.show(truncate=False)

    log("== Message length (words) by speaker ==")
    lengths = (messages.filter(~F.col("is_empty")).groupBy("role")
               .agg(F.count("*").alias("messages"),
                    F.round(F.avg("n_words"), 1).alias("mean_words"),
                    F.expr("percentile_approx(n_words, 0.5)").alias("median_words"),
                    F.expr("percentile_approx(n_words, 0.9)").alias("p90_words"),
                    F.max("n_words").alias("max_words"))
               .orderBy("role", ascending=False))
    lengths.show(truncate=False)

    log("== Messages per session ==")
    per_session = sessions.agg(
        F.round(F.avg("n_messages"), 1).alias("mean"),
        F.expr("percentile_approx(n_messages, 0.5)").alias("median"),
        F.expr("percentile_approx(n_messages, 0.9)").alias("p90"),
        F.max("n_messages").alias("max"))
    per_session.show()

    log("== Where the answer sits: speaker of evidence messages ==")
    ev_role = (messages.filter("has_answer").groupBy("role").count().orderBy(F.desc("count")))
    ev_role.show()

    # ---- join the published summaries and facts
    coverage_by_type = None
    if ext_dir and os.path.exists(os.path.join(ext_dir, "summaries.jsonl")):
        summ, facts = _load_extractions(spark, ext_dir)
        joined = (sessions.join(summ, "session_id", "left").join(facts, "session_id", "left")
                  .withColumn("has_summary", F.coalesce(~F.col("summary_missing"), F.lit(False)))
                  .withColumn("has_facts", F.coalesce(~F.col("facts_missing"), F.lit(False))))
        joined.cache()
        log("== Coverage of the published summaries and facts (left join on session id) ==")
        cov = (joined.groupBy(F.when(F.col("is_evidence"), "evidence sessions").otherwise("other sessions").alias("group"))
               .agg(F.count("*").alias("sessions"),
                    F.round(100 * F.avg(F.col("has_summary").cast("int")), 1).alias("pct_with_summary"),
                    F.round(100 * F.avg(F.col("has_facts").cast("int")), 1).alias("pct_with_facts"),
                    F.round(F.avg("n_facts"), 1).alias("mean_facts"))
               .orderBy("group"))
        cov.show(truncate=False)
        cov.toPandas().to_csv(out / "coverage.csv", index=False)

        ev_cov = (question_sessions.filter("is_evidence")
                  .join(joined.select("session_id", "has_summary", "has_facts"), "session_id", "left")
                  .withColumn("covered", F.coalesce(F.col("has_summary") & F.col("has_facts"), F.lit(False))))
        q_cov = (ev_cov.groupBy("question_id", "question_type").agg(F.min(F.col("covered").cast("int")).alias("covered"))
                 .filter(~F.col("question_id").endswith("_abs")))
        coverage_by_type = (q_cov.groupBy("question_type")
                            .agg(F.count("*").alias("questions"), F.sum("covered").alias("fully_covered"))
                            .withColumn("pct_covered", F.round(100 * F.col("fully_covered") / F.col("questions"), 1))
                            .orderBy("question_type"))
        log("== Answerable questions whose evidence sessions all have a summary and facts ==")
        coverage_by_type.show(truncate=False)
        coverage_by_type.toPandas().to_csv(out / "coverage_by_question_type.csv", index=False)
        overview["questions_fully_covered"] = int(q_cov.agg(F.sum("covered")).first()[0] or 0)
        if write_parquet:
            joined.write.mode("overwrite").parquet(str(out / "sessions.parquet"))
    elif write_parquet:
        sessions.write.mode("overwrite").parquet(str(out / "sessions.parquet"))

    if write_parquet:
        messages.write.mode("overwrite").parquet(str(out / "messages.parquet"))
        log(f"cleaned tables written as Parquet: {out / 'messages.parquet'}, {out / 'sessions.parquet'}")

    # ---- save tables
    (out / "overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")
    qtypes.toPandas().to_csv(out / "question_types.csv", index=False)
    lengths.toPandas().to_csv(out / "message_lengths.csv", index=False)

    # ---- charts (data pulled to the driver only as small histograms)
    bins = np.unique(np.round(np.logspace(0, np.log10(5000), 36)).astype(int))
    plt, fig, ax = _fig()
    for role in ("user", "assistant"):
        w = np.array([r[0] for r in messages.filter((F.col("role") == role) & ~F.col("is_empty"))
                      .select("n_words").collect()])
        ax.hist(np.clip(w, 1, bins[-1]), bins=bins, histtype="step", linewidth=2, color=ROLE_COLORS[role],
                label=f"{role} (median {int(np.median(w))} words)")
    ax.set_xscale("log")
    _style(ax, "Message length by speaker", "words per message (log scale)", "messages")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(); fig.savefig(out / "message_lengths.png", dpi=160); plt.close(fig)

    qt = qtypes.toPandas()
    plt, fig, ax = _fig(7.5, 3.8)
    ax.barh(qt["question_type"][::-1], qt["count"][::-1], color=FORMAT_COLORS["raw"], height=0.6)
    for y, v in enumerate(qt["count"][::-1]):
        ax.text(v + max(qt["count"]) * 0.01, y, str(v), va="center", fontsize=9, color=INK)
    _style(ax, f"Answerable questions by type ({int(qt['count'].sum())} total)", "questions", "")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout(); fig.savefig(out / "question_types.png", dpi=160); plt.close(fig)

    if coverage_by_type is not None:
        cb = coverage_by_type.toPandas()
        plt, fig, ax = _fig(7.5, 3.8)
        ax.barh(cb["question_type"][::-1], cb["pct_covered"][::-1], color=FORMAT_COLORS["raw"], height=0.6)
        for y, (p, n, c) in enumerate(zip(cb["pct_covered"][::-1], cb["questions"][::-1], cb["fully_covered"][::-1])):
            ax.text(p + 1, y, f"{p:.0f}%  ({c}/{n})", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 115)
        _style(ax, "Questions whose evidence has published summaries and facts", "% of questions", "")
        ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.8)
        fig.tight_layout(); fig.savefig(out / "coverage_by_question_type.png", dpi=160); plt.close(fig)

    spark.stop()
    log(f"\nsaved tables and charts to {out}")
    return overview


def analyze_results(run_dir: str, out_dir: str | None = None, k: int = 5, log=print) -> Path:
    from pyspark.sql import functions as F

    run = Path(run_dir)
    out = Path(out_dir) if out_dir else run / "spark"
    out.mkdir(parents=True, exist_ok=True)
    spark = spark_session(memory="2g")
    df = spark.read.json(str(run / "per_question.jsonl"))
    sess, turn = f"sess_any@{k}", f"turn_any@{k}"

    log(f"== Recall@{k} by archive size and format (Spark aggregation over {df.count():,} rows) ==")
    by_size = (df.groupBy("size", "format")
               .agg(F.count("*").alias("questions"),
                    F.round(F.avg(F.col(f"`{sess}`")), 3).alias(f"session_recall@{k}"),
                    F.round(F.avg(F.col(f"`{turn}`")), 3).alias(f"message_recall@{k}"),
                    F.round(F.expr("percentile_approx(search_ms, 0.5)"), 3).alias("median_search_ms"),
                    F.round(F.avg("index_mb"), 2).alias("mean_index_mb"))
               .orderBy("size", "format"))
    by_size.show(50, truncate=False)
    by_size.toPandas().to_csv(out / "recall_by_size_format.csv", index=False)

    largest = df.agg(F.max("size")).first()[0]
    log(f"== Session recall@{k} by question type at {largest:,} messages ==")
    by_type = (df.filter(F.col("size") == largest).groupBy("qtype").pivot("format")
               .agg(F.round(F.avg(F.col(f"`{sess}`")), 3)).orderBy("qtype"))
    by_type.show(truncate=False)
    by_type.toPandas().to_csv(out / "recall_by_question_type.csv", index=False)

    # chart: session recall vs archive size, one line per format, direct end labels
    pdf = by_size.toPandas()
    plt, fig, ax = _fig(7.5, 4.4)
    formats = [f for f in ("raw", "summary", "facts", "hybrid") if f in set(pdf["format"])]
    ends = []
    for f in formats:
        d = pdf[pdf["format"] == f].sort_values("size")
        ax.plot(d["size"], d[f"session_recall@{k}"], color=FORMAT_COLORS[f], linewidth=2,
                marker=FORMAT_MARKERS[f], markersize=7, label=f)
        ends.append([float(d[f"session_recall@{k}"].iloc[-1]), f, int(d["size"].iloc[-1])])
    # end labels, spread apart so lines that finish close together stay readable
    ends.sort()
    placed = []
    for value, f, x in ends:
        y = value if not placed else max(value, placed[-1] + 0.055)
        placed.append(y)
        ax.annotate(f"{f} {value:.2f}", (x, value), xytext=(x * 1.12, y), textcoords="data",
                    va="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    sizes = sorted(set(pdf["size"]))
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s // 1000}K" if s >= 1000 else str(s) for s in sizes])
    ax.set_ylim(0, 1.02)
    ax.set_xlim(min(sizes) / 1.3, max(sizes) * 2.2)
    _style(ax, f"Right conversation in the top {k}, by history size", "messages in history (log scale)",
           f"share of questions")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "recall_by_size.png", dpi=160); plt.close(fig)

    spark.stop()
    log(f"saved to {out}")
    return out
