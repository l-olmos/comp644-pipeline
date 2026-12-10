"""Run the benchmark: every question x every archive size x every memory format."""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .archive import build_all
from .data import Pool
from .embed import embed_cached
from .extract import load_extractions
from .formats import Records, build_facts, build_hybrid, build_raw, build_summary
from .system import hardware_info, peak_rss_mb


def _rank(rec: Records, idx: np.ndarray, scores: np.ndarray, k: int, collapse_turns: bool) -> list[int]:
    """Return record indices of the top-k results (best first)."""
    if collapse_turns:
        m = min(len(idx), k * 20)
    else:
        m = min(len(idx), k)
    if m == 0:
        return []
    top = np.argpartition(-scores, m - 1)[:m]
    top = top[np.argsort(-scores[top])]
    ranked = idx[top]
    if not collapse_turns:
        return ranked.tolist()
    seen, out = set(), []
    for r in ranked.tolist():
        key = (rec.session[r], int(rec.turn[r]))
        if key not in seen:
            seen.add(key); out.append(r)
            if len(out) == k:
                break
    return out


def select_questions(questions, ext_dir: Path | None, need_ext: bool, all_questions: bool, log=print):
    """Load extractions if needed and drop questions whose evidence lacks a summary or facts.

    Returns (questions, summaries, facts, ext_meta, coverage). Every format is then
    compared on the same questions.
    """
    summaries, facts, ext_meta = {}, {}, {}
    coverage = {"questions_before_filter": len(questions), "dropped_for_missing_evidence": 0,
                "filter": "none"}
    if not need_ext:
        return questions, summaries, facts, ext_meta, coverage
    if ext_dir is None or not (ext_dir / "facts.jsonl").exists():
        raise SystemExit("summary/facts/hybrid need extractions: pass --extractions DIR "
                         "(unpack a bundle with `chatscale fetch`, or make one with `chatscale extract`).")
    summaries, facts, ext_meta = load_extractions(ext_dir)
    if not all_questions:
        def covered(k):
            return (k in summaries and not summaries[k].get("missing")
                    and k in facts and not facts[k].get("missing"))
        kept = [q for q in questions if all(covered(k) for k in q.evidence_keys)]
        coverage.update(dropped_for_missing_evidence=len(questions) - len(kept),
                        filter="evidence sessions must have a summary and facts")
        if len(kept) < len(questions):
            log(f"{len(questions) - len(kept)} of {len(questions)} questions dropped: an evidence session has no "
                f"summary or facts. All formats use the remaining {len(kept)} (use --all-questions to keep all).")
        questions = kept
        if not questions:
            raise SystemExit("no questions left after dropping those with uncovered evidence sessions")
    return questions, summaries, facts, ext_meta, coverage


def run_benchmark(pool: Pool, sizes: list[int], formats: list[str], embedder, ext_dir: Path | None,
                  out_root: Path, cache_dir: Path, roles: str = "all", ks: tuple[int, ...] = (5, 10),
                  seed: int = 0, limit: int | None = None, filler: str = "shared",
                  max_chars: int = 2000, all_questions: bool = False, log=print) -> Path:
    t_start = time.time()
    questions = pool.questions[:limit] if limit else pool.questions
    sizes = sorted(sizes)

    need_ext = any(f in formats for f in ("summary", "facts", "hybrid"))
    questions, summaries, facts, ext_meta, coverage = select_questions(
        questions, ext_dir, need_ext, all_questions, log)

    log(f"{len(questions)} questions, sizes {sizes}, formats {formats}")
    histories = build_all(pool, questions, sizes, seed, filler)
    needed = sorted({k for h in histories.values() for k in h[sizes[-1]]})
    log(f"{len(needed):,} distinct sessions needed across all histories")

    # ---- build record tables
    recs: dict[str, Records] = {}
    if need_ext:
        missing = [k for k in needed if k not in summaries or k not in facts]
        if missing:
            raise SystemExit(f"{len(missing):,} of {len(needed):,} needed sessions have no extraction in {ext_dir}. "
                             "Extraction may be unfinished (`chatscale info` shows which sizes are ready), "
                             "or it was built with different data, sizes, seed or filler mode. "
                             "Run `chatscale extract` with the same settings to fill the gaps.")
        if ext_meta.get("dataset_hash") and ext_meta["dataset_hash"] != pool.dataset_hash:
            log("WARNING: extractions were made from a different dataset file (hash mismatch).")

    if "raw" in formats or "hybrid" in formats:
        recs["raw"] = build_raw(pool, needed, roles)
    if "summary" in formats:
        recs["summary"] = build_summary(needed, summaries)
    if "facts" in formats or "hybrid" in formats:
        recs["facts"] = build_facts(needed, facts)

    rates: dict[str, float] = {}
    for name, r in recs.items():
        r.vectors, r.cost = embed_cached(embedder, r.texts, cache_dir, name, log=log, max_chars=max_chars)
        rates[name] = round(float(r.cost.mean()), 6) if len(r.cost) else 0.0
    if "hybrid" in formats:
        h = build_hybrid(recs["raw"], recs["facts"])
        keep = recs["facts"].turn >= 0
        h.cost = np.concatenate([recs["raw"].cost, recs["facts"].cost[keep]])
        recs["hybrid"] = h

    t0 = time.perf_counter()
    qvecs = embedder.embed_queries([q.question for q in questions])
    query_embed_ms = (time.perf_counter() - t0) * 1000 / max(len(questions), 1)
    dim = qvecs.shape[1]

    # ---- evaluate
    out_dir = out_root / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    kmax = max(ks)
    rows = []
    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as fq:
        for qi, q in enumerate(questions):
            ev_sessions = set(q.evidence_keys)
            ev_turns = set(q.evidence_turns)
            for size in sizes:
                hist = histories[q.qid][size]
                n_msgs = sum(pool.sessions[k].n_messages for k in hist)
                for fmt in formats:
                    rec = recs[fmt]
                    parts = [rec.by_session[k] for k in hist if k in rec.by_session]
                    idx = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
                    if len(idx):
                        sub = rec.vectors[idx]
                        t0 = time.perf_counter()
                        scores = sub @ qvecs[qi]
                        top = _rank(rec, idx, scores, kmax, collapse_turns=(fmt == "hybrid"))
                        search_ms = (time.perf_counter() - t0) * 1000
                    else:
                        top, search_ms = [], 0.0

                    row = {"qid": q.qid, "qtype": q.qtype, "size": size, "messages": n_msgs,
                           "format": fmt, "records": int(len(idx)),
                           "index_mb": round((len(idx) * dim * 4 + int(rec.text_bytes[idx].sum())) / 2**20, 3),
                           "search_ms": round(search_ms, 3),
                           "embed_s": round(float(rec.cost[idx].sum()), 2),
                           "extract_s": round(sum(rec.extract_seconds.get(k, 0.0) for k in hist), 2)}
                    for k in ks:
                        got_s = {rec.session[r] for r in top[:k]}
                        row[f"sess_any@{k}"] = float(bool(got_s & ev_sessions))
                        row[f"sess_all@{k}"] = float(ev_sessions <= got_s)
                        if fmt != "summary" and ev_turns:
                            got_t = {(rec.session[r], int(rec.turn[r])) for r in top[:k] if rec.turn[r] >= 0}
                            row[f"turn_any@{k}"] = float(bool(got_t & ev_turns))
                        else:
                            row[f"turn_any@{k}"] = None
                    row["top"] = [[rec.session[r], int(rec.turn[r])] for r in top[:kmax]]
                    fq.write(json.dumps(row) + "\n")
                    rows.append(row)
            if (qi + 1) % 50 == 0 or qi + 1 == len(questions):
                log(f"  evaluated {qi + 1}/{len(questions)} questions")

    _write_summary(rows, out_dir, ks)
    meta = {
        "chatscale_version": __version__, "finished": datetime.now().isoformat(timespec="seconds"),
        "wall_seconds": round(time.time() - t_start, 1), "peak_rss_mb": round(peak_rss_mb(), 1),
        "hardware": hardware_info(), "data_files": pool.source_files, "dataset_hash": pool.dataset_hash,
        "n_questions": len(questions), "question_coverage": coverage, "sizes": sizes, "formats": formats, "roles": roles,
        "ks": list(ks), "seed": seed, "filler": filler, "filler_source": pool.filler_source, "embed_max_chars": max_chars, "embedder": {"backend": embedder.name, "model": embedder.model_id, "dim": dim},
        "mean_embed_seconds_per_record": rates, "query_embed_ms": round(query_embed_ms, 2),
        "extractions": ext_meta,
        "notes": {"embed_s": "estimated embedding time for one history on THIS machine",
                  "extract_s": "LLM extraction time on the machine that made the extractions",
                  "index_mb": "vectors (float32) + record text for one history",
                  "search_ms": "brute-force cosine top-k over one history, excluding query embedding"},
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"done in {meta['wall_seconds']}s, peak RAM {meta['peak_rss_mb']} MB -> {out_dir}")
    return out_dir


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def _write_summary(rows: list[dict], out_dir: Path, ks) -> None:
    metrics = [f"{m}@{k}" for k in ks for m in ("sess_any", "sess_all", "turn_any")]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["size"], r["format"])].append(r)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["size", "format", "n", "mean_messages", "mean_records", *metrics,
                    "mean_index_mb", "median_search_ms", "mean_embed_s", "mean_extract_s"])
        for (size, fmt), rs in sorted(groups.items()):
            w.writerow([size, fmt, len(rs), round(np.mean([r["messages"] for r in rs])),
                        round(np.mean([r["records"] for r in rs])),
                        *[_mean([r[m] for r in rs]) for m in metrics],
                        _mean([r["index_mb"] for r in rs]),
                        round(float(np.median([r["search_ms"] for r in rs])), 3),
                        _mean([r["embed_s"] for r in rs]), _mean([r["extract_s"] for r in rs])])

    k = min(ks)
    by_type = defaultdict(list)
    for r in rows:
        by_type[(r["qtype"], r["size"], r["format"])].append(r)
    with (out_dir / "by_question_type.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_type", "size", "format", "n", f"sess_any@{k}", f"turn_any@{k}"])
        for (qt, size, fmt), rs in sorted(by_type.items()):
            w.writerow([qt, size, fmt, len(rs), _mean([r[f"sess_any@{k}"] for r in rs]),
                        _mean([r[f"turn_any@{k}"] for r in rs])])
