"""Does search return the current version of a fact that changed?

LongMemEval's knowledge-update questions ("Where do I live now?") have an older
session with the original fact and a newer one with the update. The main score
counts a question as found if either shows up, so it cannot tell whether search
returned the current fact. This scores the 72 questions on three things:

found any      some evidence session is in the top 5 (the main score)
found current  the session with the current fact is in the top 5
stale only     the old session is in the top 5 but the current one is not:
               a model reading these 5 would answer with the outdated fact

The current session is the evidence session whose answer-marked messages contain
the expected answer (the latest such one if several); otherwise the latest-dated
evidence session.

Strategies (all return 5 original messages):

flat        similarity only (= the `raw` format)
supersede   the 30 most similar messages are checked in pairs: when a message from a
            later-dated conversation is very similar to one from an earlier
            conversation (similarity >= --tau, i.e. they say something about the same
            thing), the older one is moved below the newer one. Uses only message
            dates, which every chat export has. Applied to every question, so its
            effect on the other question types is reported too.

Defaults to one-person histories (--filler-source generic): with many simulated
people mixed, "a later, similar message" is often someone else's, which is the
provenance problem rather than the version problem.
"""
from __future__ import annotations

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
from .formats import build_raw
from .run import select_questions
from .strategies import _mcnemar_p, _topk, _write_csv

KU = "knowledge-update"


def _when(date: str) -> float:
    """Session date ('2023/05/20 (Sat) 02:21') as a sortable number; unknown dates sort first."""
    for fmt, n in (("%Y/%m/%d (%a) %H:%M", None), ("%Y/%m/%d", 10)):
        try:
            return datetime.strptime(date if n is None else date[:n], fmt).timestamp()
        except (ValueError, TypeError):
            continue
    return float("-inf")


def current_session(pool: Pool, q) -> tuple[str, str]:
    """(pool key of the session holding the current fact, how it was decided)."""
    ans = q.answer.strip().lower()
    with_answer = []
    if 0 < len(ans) <= 60:
        for key, t in q.evidence_turns:
            if ans in pool.sessions[key].turns[t].content.lower():
                with_answer.append(key)
    if with_answer:
        return max(set(with_answer), key=lambda k: _when(pool.sessions[k].date)), "answer text"
    return max(q.evidence_keys, key=lambda k: _when(pool.sessions[k].date)), "latest date"


def supersede(cand: np.ndarray, scores: np.ndarray, vecs: np.ndarray, when: np.ndarray,
              codes: np.ndarray, tau: float, k: int) -> np.ndarray:
    """Re-order candidates so an older message ranks below a newer, very similar one."""
    sims = vecs @ vecs.T
    new = scores[cand].astype(float).copy()
    order = np.argsort(-when, kind="stable")              # newest first, so superseders are settled first
    for i in order:
        later = (when > when[i]) & (codes != codes[i]) & (sims[i] >= tau)
        if later.any():
            new[i] = min(new[i], new[later].min() - 1e-6)
    return cand[np.argsort(-new, kind="stable")[:k]]


def run_updates(pool: Pool, sizes: list[int], embedder, ext_dir: Path | None, out_root: Path, cache_dir: Path,
                seed: int = 0, limit: int | None = None, filler: str = "shared", max_chars: int = 2000,
                tau: float = 0.8, n_cand: int = 30, k: int = 5, log=print) -> Path:
    t_start = time.time()
    sizes = sorted(sizes)
    questions = pool.questions[:limit] if limit else pool.questions
    # every question, including the knowledge-update ones the format comparison had to drop
    questions, *_ = select_questions(questions, None, False, True, log)
    n_ku = sum(q.qtype == KU for q in questions)
    if not n_ku:
        raise SystemExit("no knowledge-update questions in this data")
    histories = build_all(pool, questions, sizes, seed, filler)
    needed = sorted({key for h in histories.values() for key in h[sizes[-1]]})
    log(f"{len(questions)} questions ({n_ku} knowledge-update), sizes {sizes}, filler source {pool.filler_source}, "
        f"tau {tau}; {len(needed):,} sessions")

    raw = build_raw(pool, needed, "all")
    raw.vectors, _ = embed_cached(embedder, raw.texts, cache_dir, "raw", log=log, max_chars=max_chars)
    code_of = {key: i for i, key in enumerate(needed)}
    raw_code = np.fromiter((code_of[s] for s in raw.session), dtype=np.int64, count=len(raw.session))
    raw_when = np.fromiter((_when(pool.sessions[s].date) for s in raw.session), dtype=float, count=len(raw.session))
    qvecs = embedder.embed_queries([q.question for q in questions])

    out_dir = out_root / datetime.now().strftime("updates-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, decided = [], defaultdict(int)
    with (out_dir / "updates.jsonl").open("w", encoding="utf-8") as f:
        for qi, q in enumerate(questions):
            ev = {code_of[key] for key in q.evidence_keys}
            cur = old = None
            if q.qtype == KU:
                ck, how = current_session(pool, q)
                decided[how] += 1
                cur = code_of[ck]
                old = ev - {cur}
            for size in sizes:
                idx = np.concatenate([raw.by_session[key] for key in histories[q.qid][size] if key in raw.by_session])
                scores = raw.vectors[idx] @ qvecs[qi]
                codes = raw_code[idx]
                cand = _topk(scores, n_cand)
                picks = {"flat": _topk(scores, k),
                         "supersede": supersede(cand, scores, raw.vectors[idx[cand]], raw_when[idx[cand]],
                                                codes[cand], tau, k)}
                for strat, pos in picks.items():
                    got = {int(c) for c in codes[pos]}
                    row = {"qid": q.qid, "qtype": q.qtype, "size": size, "strategy": strat,
                           "found_any": float(bool(got & ev))}
                    if cur is not None:
                        row["found_current"] = float(cur in got)
                        row["stale_only"] = float(bool(got & old) and cur not in got)
                    f.write(json.dumps(row) + "\n")
                    rows.append(row)
            if (qi + 1) % 100 == 0 or qi + 1 == len(questions):
                log(f"  {qi + 1}/{len(questions)} questions")

    summary = _summarize(rows, sizes, n_ku, dict(decided), out_dir, log)
    meta = {"chatscale_version": __version__, "finished": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.time() - t_start, 1), "n_questions": len(questions), "n_ku": n_ku,
            "sizes": sizes, "tau": tau, "candidates": n_cand, "k": k, "seed": seed, "filler": filler,
            "filler_source": pool.filler_source, "embedder": embedder.model_id,
            "current_session_decided_by": dict(decided), "summary": summary}
    (out_dir / "updates_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"done in {meta['wall_seconds']}s -> {out_dir}")
    return out_dir


def _summarize(rows, sizes, n_ku, decided, out_dir, log) -> dict:
    def mean(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    def paired(rs, key, size):
        a = {r["qid"]: r[key] for r in rs if r["size"] == size and r["strategy"] == "flat"}
        b = {r["qid"]: r[key] for r in rs if r["size"] == size and r["strategy"] == "supersede"}
        gained = sum(1 for q in a if b[q] and not a[q])
        lost = sum(1 for q in a if a[q] and not b[q])
        return gained, lost, _mcnemar_p(gained, lost)

    ku = [r for r in rows if r["qtype"] == KU]
    other = [r for r in rows if r["qtype"] != KU]
    table = []
    log(f"\n== Knowledge-update questions ({n_ku}): is the CURRENT version in the top 5? ==")
    log(f"  (current session decided by: " + ", ".join(f"{v} by {k}" for k, v in decided.items()) + ")")
    log(f"{'size':>9} {'strategy':<10} {'found any':>10} {'found current':>14} {'stale only':>11}   current vs flat")
    for size in sizes:
        for s in ("flat", "supersede"):
            rs = [r for r in ku if r["size"] == size and r["strategy"] == s]
            t = {"group": "knowledge-update", "size": size, "strategy": s, "n": len(rs),
                 "found_any": mean(rs, "found_any"), "found_current": mean(rs, "found_current"),
                 "stale_only": mean(rs, "stale_only")}
            vs = ""
            if s == "supersede":
                g, l, p = paired(ku, "found_current", size)
                t.update(gained=g, lost=l, p=p)
                vs = f"+{g} / -{l}  p={p}"
            table.append(t)
            log(f"{size:>9,} {s:<10} {t['found_any']:>10.3f} {t['found_current']:>14.3f} {t['stale_only']:>11.3f}   {vs}")
    log("  stale only = the old version is in the top 5 and the current one is not")

    log(f"\n== Other questions ({len({r['qid'] for r in other})}): does superseding hurt them? (found any) ==")
    for size in sizes:
        f_ = mean([r for r in other if r["size"] == size and r["strategy"] == "flat"], "found_any")
        s_ = mean([r for r in other if r["size"] == size and r["strategy"] == "supersede"], "found_any")
        g, l, p = paired(other, "found_any", size)
        table.append({"group": "other", "size": size, "strategy": "supersede", "found_any": s_,
                      "flat_found_any": f_, "gained": g, "lost": l, "p": p})
        log(f"{size:>9,}  flat {f_:.3f}  supersede {s_:.3f}   +{g} / -{l}  p={p}")
    _write_csv(out_dir / "updates_summary.csv", table)
    return {"rows": table, "current_decided_by": decided}
