"""Search strategies over the raw messages, and why flat search misses.

Every strategy returns original messages (5 of them, as in the main benchmark),
so all are scored the same way as the `raw` format. They differ only in how the
5 are chosen:

flat           every message ranked by similarity to the question (= the `raw` format)
user-only      only user messages are searched (uses who said what)
vote           conversations ranked by the mean of their 3 best message scores
               ("messages cooperate"); the best message of each of the top 5
               conversations is returned
summary>raw    level 1: session summaries pick N conversations;
               level 2: the 5 best messages inside those conversations
vote>raw       level 1: votes pick N conversations; level 2: the 5 best messages inside
summary>user   as summary>raw, but level 2 searches only user messages
rerank30       the 30 most similar messages are re-scored by a re-ranker (a model that
rerank100      reads the question and each message together); the best 5 are returned.
               rerank100 does the same with 100 candidates
vote>rerank    votes pick N conversations; the 3 best messages of each are re-scored
rerank30+ctx   as rerank30 / rerank100, but the re-ranker also sees the message just
rerank100+ctx  before each candidate ("assistant: What's your cat's name? / user: Her
               name's Mira."), so a reply that only makes sense in context can be recognized

The diagnosis looks at flat search only: where the right message ranked, what took
the 5 slots, and whether the question shares any words with the right message.
A date check compares how far before the question the evidence and filler sessions
are dated, to see whether a date filter could win by a quirk of how histories are built.

Everything reuses the embedding cache, so after a `run` with the same settings
only the questions are embedded again.
"""
from __future__ import annotations

import csv
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .archive import build_all
from .data import Pool
from .embed import embed_cached
from .formats import build_raw, build_summary
from .run import select_questions

BASE_STRATEGIES = ["flat", "user-only", "vote", "summary>raw", "vote>raw", "summary>user"]
RERANK_STRATEGIES = ["rerank30", "rerank100", "vote>rerank", "rerank30+ctx", "rerank100+ctx"]
CTX_CHARS = 600      # how much of the previous message the re-ranker sees with +ctx
STRATEGIES = BASE_STRATEGIES + RERANK_STRATEGIES
NEEDS_SUMMARY = {"summary>raw", "summary>user"}
RANK_BUCKETS = [(1, 5, "1-5"), (6, 10, "6-10"), (11, 30, "11-30"), (31, 100, "31-100"),
                (101, 1000, "101-1,000"), (1001, 10**9, "over 1,000")]
LEVEL1_NS = (5, 10, 30, 50, 100)

_STOP = set("""a an the and or but if of to in on at for with from by about as into over after before
is are was were be been being am do does did have has had having i me my mine myself we our you your
he she it its they them their this that these those what which who whom whose when where why how
can could would should will shall may might must just also than then there here any some all
not no yes so very too more most much many few one two first last ago get got go went tell told
know remember mentioned said say think thing things""".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2 and w not in _STOP}


def _days(date: str) -> int | None:
    try:
        return datetime.strptime(date[:10], "%Y/%m/%d").toordinal()
    except (ValueError, TypeError):
        return None


def _topk(scores: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k highest scores, best first."""
    k = min(k, len(scores))
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top], kind="stable")]


def _votes(codes: np.ndarray, scores: np.ndarray, m: int):
    """Per conversation: mean of its m best message scores, and the position of its best message.

    Returns (conversation codes, vote scores, best-message positions).
    """
    order = np.lexsort((-scores, codes))
    c = codes[order]
    start = np.r_[True, c[1:] != c[:-1]]
    starts = np.flatnonzero(start)
    grp = np.cumsum(start) - 1
    take = (np.arange(len(c)) - starts[grp]) < m
    sums = np.bincount(grp[take], weights=scores[order][take], minlength=len(starts))
    cnts = np.bincount(grp[take], minlength=len(starts))
    return c[starts], sums / np.maximum(cnts, 1), order[starts]


def _mcnemar_p(gained: int, lost: int) -> float | None:
    """Exact two-sided McNemar test on paired hit/miss outcomes."""
    n = gained + lost
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


class LexicalReranker:
    """Word-overlap re-scorer. No model; used by the tests and as a keyword baseline."""
    name = model_id = "lexical"

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        qw = _words(query)
        return np.array([len(qw & _words(t)) / (1 + math.log1p(len(t.split()))) for t in texts], dtype=float)


class CrossEncoderReranker:
    """A cross-encoder reads the question and one message together and outputs a relevance score."""
    name = "cross-encoder"

    def __init__(self, model: str, max_length: int = 512, batch_size: int = 64):
        from sentence_transformers import CrossEncoder
        self.ce = CrossEncoder(model, max_length=max_length)
        self.model_id, self.batch_size = model, batch_size
        try:
            import torch
            if torch.cuda.is_available():
                self.ce.model.half()          # about twice as fast on a T4, same ranking
        except Exception:
            pass

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        order = np.argsort([-len(t) for t in texts], kind="stable")     # similar lengths share a batch
        got = self.ce.predict([(query, texts[i]) for i in order], batch_size=self.batch_size,
                              show_progress_bar=False)
        out = np.empty(len(texts), dtype=float)
        out[order] = np.asarray(got, dtype=float).reshape(len(texts), -1)[:, 0]
        return out


def make_reranker(name: str | None):
    if not name:
        return None
    return LexicalReranker() if name == "lexical" else CrossEncoderReranker(name)


def _best_per_group(cand: np.ndarray, codes: np.ndarray, scores: np.ndarray, m: int) -> np.ndarray:
    """From candidate positions, keep the m highest-scoring messages of each conversation."""
    if len(cand) == 0:
        return cand
    order = cand[np.lexsort((-scores[cand], codes[cand]))]
    c = codes[order]
    start = np.r_[True, c[1:] != c[:-1]]
    starts = np.flatnonzero(start)
    grp = np.cumsum(start) - 1
    return order[(np.arange(len(order)) - starts[grp]) < m]


def run_strategies(pool: Pool, sizes: list[int], embedder, ext_dir: Path | None, out_root: Path,
                   cache_dir: Path, strategies: list[str] | None = None, keep: int = 30, vote_m: int = 3,
                   k: int = 5, seed: int = 0, limit: int | None = None, filler: str = "shared",
                   max_chars: int = 2000, all_questions: bool = False, check_run: Path | None = None,
                   reranker=None, log=print) -> Path:
    strategies = strategies or list(BASE_STRATEGIES + (RERANK_STRATEGIES if reranker else []))
    if any(s in RERANK_STRATEGIES for s in strategies) and reranker is None:
        raise SystemExit("rerank30, rerank100 and vote>rerank need --reranker (e.g. BAAI/bge-reranker-base)")
    bad = [s for s in strategies if s not in STRATEGIES]
    if bad:
        raise SystemExit(f"unknown strategies {bad}; choose from {STRATEGIES}")
    if "flat" not in strategies:
        strategies = ["flat"] + strategies           # the baseline everything is compared with
    sizes = sorted(sizes)
    t_start = time.time()

    questions = pool.questions[:limit] if limit else pool.questions
    # Load extractions whenever they exist, so the question set matches `chatscale run`
    # with summaries/facts (the same questions are dropped).
    has_ext = ext_dir is not None and (ext_dir / "facts.jsonl").exists()
    if any(s in NEEDS_SUMMARY for s in strategies) and not has_ext:
        raise SystemExit("summary>raw and summary>user need --extractions (or leave them out with --strategies)")
    questions, summaries, _facts, ext_meta, coverage = select_questions(
        questions, ext_dir if has_ext else None, has_ext, all_questions, log)

    histories = build_all(pool, questions, sizes, seed, filler)
    needed = sorted({key for h in histories.values() for key in h[sizes[-1]]})
    log(f"{len(questions)} questions, sizes {sizes}, strategies {strategies}; {len(needed):,} sessions")

    raw = build_raw(pool, needed, "all")
    raw.vectors, _ = embed_cached(embedder, raw.texts, cache_dir, "raw", log=log, max_chars=max_chars)
    code_of = {key: i for i, key in enumerate(needed)}
    raw_code = np.fromiter((code_of[s] for s in raw.session), dtype=np.int64, count=len(raw.session))
    raw_user = np.fromiter((pool.sessions[s].turns[t].role == "user" for s, t in zip(raw.session, raw.turn)),
                           dtype=bool, count=len(raw.session))
    raw_words = np.fromiter((len(t.split()) for t in raw.texts), dtype=np.int64, count=len(raw.texts))

    summ_row = np.full(len(needed), -1, dtype=np.int64)
    summ_vecs = None
    if any(s in NEEDS_SUMMARY for s in strategies):
        have = [key for key in needed if key in summaries]
        summ = build_summary(have, summaries)
        summ.vectors, _ = embed_cached(embedder, summ.texts, cache_dir, "summary", log=log, max_chars=max_chars)
        summ_vecs = summ.vectors
        for i, key in enumerate(summ.session):
            summ_row[code_of[key]] = i

    qvecs = embedder.embed_queries([q.question for q in questions])

    out_dir = out_root / datetime.now().strftime("strategies-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, diag, level1 = [], [], []
    with (out_dir / "strategies.jsonl").open("w", encoding="utf-8") as fs, \
         (out_dir / "diagnosis.jsonl").open("w", encoding="utf-8") as fd:
        for qi, q in enumerate(questions):
            qv = qvecs[qi]
            ev_codes = {code_of[key] for key in q.evidence_keys}
            ev_turns = {(code_of[key], t) for key, t in q.evidence_turns}
            q_words = _words(q.question)
            ev_text = " ".join(pool.sessions[key].turns[t].content for key, t in q.evidence_turns)
            overlap = len(q_words & _words(ev_text))
            rr_scores: dict[tuple, float] = {}      # re-ranker score per (message, with context), shared by all sizes
            for size in sizes:
                hist = histories[q.qid][size]
                idx = np.concatenate([raw.by_session[key] for key in hist if key in raw.by_session])
                codes, user = raw_code[idx], raw_user[idx]
                turns = raw.turn[idx]
                t0 = time.perf_counter()
                scores = raw.vectors[idx] @ qv
                score_ms = (time.perf_counter() - t0) * 1000
                hist_codes = np.fromiter((code_of[key] for key in hist), dtype=np.int64, count=len(hist))

                def hits(pos):
                    sess = {int(codes[p]) for p in pos}
                    trn = {(int(codes[p]), int(turns[p])) for p in pos}
                    return float(bool(sess & ev_codes)), (float(bool(trn & ev_turns)) if ev_turns else None)

                cache = {}

                def votes():
                    if "v" not in cache:
                        cache["v"] = _votes(codes, scores, vote_m)
                    return cache["v"]

                def summary_rank():
                    if "s" not in cache:
                        rws = summ_row[hist_codes]
                        ok = rws >= 0
                        sc = np.full(len(hist_codes), -np.inf)
                        sc[ok] = summ_vecs[rws[ok]] @ qv
                        cache["s"] = hist_codes[_topk(sc, len(sc))]
                    return cache["s"]

                def rerank(cand, ctx=False):
                    """Re-score candidate positions with the re-ranker; return the best k positions."""
                    gids = [(int(g), ctx) for g in idx[cand]]
                    new = [g for g in gids if g not in rr_scores]
                    if new:
                        sc = reranker.score(q.question, [_rerank_text(pool, raw, g, ctx, max_chars) for g, _ in new])
                        rr_scores.update(zip(new, sc.tolist()))
                    rs = np.array([rr_scores[g] for g in gids])
                    return cand[np.argsort(-rs, kind="stable")[:k]]

                def inside(conv_codes, user_only=False):
                    mask = np.isin(codes, conv_codes)
                    if user_only:
                        mask &= user
                    cand = np.flatnonzero(mask)
                    return cand[_topk(scores[cand], k)], int(mask.sum())

                for strat in strategies:
                    t0 = time.perf_counter()
                    if strat == "flat":
                        pos, compared = _topk(scores, k), len(idx)
                    elif strat == "user-only":
                        cand = np.flatnonzero(user)
                        pos, compared = cand[_topk(scores[cand], k)], int(user.sum())
                    elif strat == "vote":
                        vc, vs, best = votes()
                        pos, compared = best[_topk(vs, k)], len(idx)
                    elif strat.startswith(("rerank30", "rerank100")):
                        n = 30 if strat.startswith("rerank30") else 100
                        cand = _topk(scores, n)
                        pos, compared = rerank(cand, ctx=strat.endswith("+ctx")), len(idx) + len(cand)
                    elif strat == "vote>rerank":
                        vc, vs, _ = votes()
                        cand = _best_per_group(np.flatnonzero(np.isin(codes, vc[_topk(vs, keep)])),
                                               codes, scores, vote_m)
                        pos, compared = rerank(cand), len(idx) + len(cand)
                    elif strat == "vote>raw":
                        vc, vs, _ = votes()
                        pos, n_in = inside(vc[_topk(vs, keep)])
                        compared = len(idx)
                    else:   # summary>raw, summary>user
                        pos, n_in = inside(summary_rank()[:keep], user_only=(strat == "summary>user"))
                        compared = len(hist) + n_in
                    ms = (time.perf_counter() - t0) * 1000 + score_ms
                    s_hit, t_hit = hits(pos)
                    row = {"qid": q.qid, "qtype": q.qtype, "size": size, "strategy": strat,
                           f"sess@{k}": s_hit, f"turn@{k}": t_hit, "compared": compared,
                           "search_ms": round(ms, 3)}
                    fs.write(json.dumps(row) + "\n")
                    rows.append(row)

                # level-1 hit rates: does the right conversation survive the first cut?
                l1 = {"qid": q.qid, "size": size}
                if summ_vecs is not None:
                    sr = summary_rank()
                    for n in sorted(set(LEVEL1_NS) | {keep}):
                        l1[f"summary@{n}"] = float(bool(set(sr[:n].tolist()) & ev_codes))
                vc, vs, _ = votes()
                vr = vc[_topk(vs, len(vs))]
                for n in sorted(set(LEVEL1_NS) | {keep}):
                    l1[f"vote@{n}"] = float(bool(set(vr[:n].tolist()) & ev_codes))
                level1.append(l1)

                # diagnosis of flat search
                in_ev = np.isin(codes, list(ev_codes))
                best_ev_sess = scores[in_ev].max()
                ev_mask = np.array([(int(c), int(t)) in ev_turns for c, t in zip(codes[in_ev], turns[in_ev])])
                best_ev_turn = scores[in_ev][ev_mask].max() if ev_mask.any() else None
                top = _topk(scores, k)
                d = {"qid": q.qid, "qtype": q.qtype, "size": size,
                     "hit": float(bool(in_ev[top].any())),
                     "session_rank": int((scores > best_ev_sess).sum()) + 1,
                     "turn_rank": None if best_ev_turn is None else int((scores > best_ev_turn).sum()) + 1,
                     "top_assistant": int((~user[top]).sum()), "top_words": float(raw_words[idx][top].mean()),
                     "history_assistant_share": round(float((~user).mean()), 4),
                     "history_words": round(float(raw_words[idx].mean()), 1),
                     "question_words": len(q_words), "shared_words": overlap,
                     "evidence_roles": sorted({pool.sessions[key].turns[t].role for key, t in q.evidence_turns}),
                     "evidence_words": len(ev_text.split())}
                if size == sizes[-1]:
                    qd = _days(q.question_date)
                    ev_days = [qd - _days(pool.sessions[key].date) for key in q.evidence_keys
                               if qd is not None and _days(pool.sessions[key].date) is not None]
                    fill_days = [qd - _days(pool.sessions[key].date) for key in hist
                                 if key not in q.evidence_keys and qd is not None and _days(pool.sessions[key].date) is not None]
                    d["evidence_days_before"] = ev_days
                    d["filler_days_before_median"] = float(np.median(fill_days)) if fill_days else None
                    d["filler_after_question_share"] = round(float(np.mean([x < 0 for x in fill_days])), 4) if fill_days else None
                    if fill_days and ev_days:
                        # how many filler sessions are dated at least as close to the question as the evidence
                        nearest = min(abs(x) for x in ev_days)
                        d["filler_as_close_share"] = round(float(np.mean([abs(x) <= nearest for x in fill_days])), 4)
                fd.write(json.dumps(d) + "\n")
                diag.append(d)
            if (qi + 1) % 50 == 0 or qi + 1 == len(questions):
                log(f"  {qi + 1}/{len(questions)} questions")

    summary = _summarize(rows, diag, level1, strategies, sizes, k, out_dir, log, keep)
    consistent = _check_against_run(rows, check_run, k, log) if check_run else None
    meta = {"chatscale_version": __version__, "finished": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.time() - t_start, 1), "n_questions": len(questions),
            "question_coverage": coverage, "sizes": sizes, "strategies": strategies, "keep": keep,
            "vote_m": vote_m, "k": k, "seed": seed, "filler": filler, "filler_source": pool.filler_source, "dataset_hash": pool.dataset_hash,
            "embedder": {"backend": embedder.name, "model": embedder.model_id}, "extractions": ext_meta,
            "reranker": getattr(reranker, "model_id", None),
            "flat_matches_run": consistent, "results": summary}
    (out_dir / "strategies_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _charts(rows, diag, strategies, sizes, k, out_dir, keep)
    log(f"done in {meta['wall_seconds']}s -> {out_dir}")
    return out_dir


def _check_against_run(rows, run_dir: Path, k: int, log) -> bool:
    """flat is the same search as the `raw` format, so on the same settings the numbers must agree."""
    path = Path(run_dir) / "summary.csv"
    if not path.exists():
        log(f"(no summary.csv in {run_dir}; consistency check skipped)")
        return None
    raw = {int(r["size"]): float(r[f"sess_any@{k}"]) for r in csv.DictReader(path.open(encoding="utf-8"))
           if r["format"] == "raw" and r.get(f"sess_any@{k}")}
    ok = True
    for size, want in sorted(raw.items()):
        got = _mean([r[f"sess@{k}"] for r in rows if r["strategy"] == "flat" and r["size"] == size])
        if got is None:
            continue
        if abs(got - want) > 0.005:
            ok = False
            log(f"WARNING: flat at {size:,} messages = {got:.3f}, but raw in {Path(run_dir).name} = {want:.3f}. "
                "They should be identical; the two runs used different settings or different embeddings.")
    if ok:
        log(f"\nconsistency check passed: flat matches raw from {Path(run_dir).name} at every shared size")
    return ok


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def _summarize(rows, diag, level1, strategies, sizes, k, out_dir, log, keep: int = 30) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["size"], r["strategy"])].append(r)
    flat_hit = {(r["qid"], r["size"]): r[f"sess@{k}"] for r in rows if r["strategy"] == "flat"}
    table = []
    for size in sizes:
        for s in strategies:
            rs = by[(size, s)]
            gained = sum(1 for r in rs if r[f"sess@{k}"] and not flat_hit[(r["qid"], size)])
            lost = sum(1 for r in rs if not r[f"sess@{k}"] and flat_hit[(r["qid"], size)])
            table.append({"size": size, "strategy": s, "n": len(rs),
                          f"sess@{k}": _mean([r[f"sess@{k}"] for r in rs]),
                          f"turn@{k}": _mean([r[f"turn@{k}"] for r in rs]),
                          "mean_compared": round(float(np.mean([r["compared"] for r in rs]))),
                          "median_search_ms": round(float(np.median([r["search_ms"] for r in rs])), 3),
                          "gained_vs_flat": gained, "lost_vs_flat": lost,
                          "p_vs_flat": None if s == "flat" else _mcnemar_p(gained, lost)})
    _write_csv(out_dir / "strategies.csv", table)

    big = sizes[-1]
    types = defaultdict(list)
    for r in rows:
        if r["size"] == big:
            types[(r["qtype"], r["strategy"])].append(r[f"sess@{k}"])
    by_type = [{"question_type": qt, "strategy": s, "n": len(v), f"sess@{k}": _mean(v)}
               for (qt, s), v in sorted(types.items())]
    _write_csv(out_dir / "strategies_by_type.csv", by_type)

    l1_rows = []
    for size in sizes:
        ls = [x for x in level1 if x["size"] == size]
        for key in ls[0]:
            if key not in ("qid", "size"):
                l1_rows.append({"size": size, "level1": key, "kept_right_conversation": _mean([x[key] for x in ls])})
    _write_csv(out_dir / "level1_recall.csv", l1_rows)

    # ---- print
    log(f"\n== Right conversation in the top {k} (share of questions) ==")
    log(f"{'strategy':<14}" + "".join(f"{s:>10,}" for s in sizes) + f"   exact msg @{big:,}   vs flat @{big:,}")
    for s in strategies:
        cells = {t["size"]: t for t in table if t["strategy"] == s}
        last = cells[big]
        vs = "" if s == "flat" else f"+{last['gained_vs_flat']} / -{last['lost_vs_flat']}  p={last['p_vs_flat']}"
        tr = "–" if last[f"turn@{k}"] is None else f"{last[f'turn@{k}']:.3f}"
        log(f"{s:<14}" + "".join(f"{cells[z][f'sess@{k}']:>10.3f}" for z in sizes) + f"   {tr:>11}   {vs}")
    log("(+gained / -lost: questions this strategy finds that flat misses, and the reverse; p: exact McNemar test)")

    rr = [s for s in strategies if s in RERANK_STRATEGIES]
    if rr:
        log(f"\n== Re-ranking: result vs best possible (a perfect re-ranker of the same candidates) ==")
        for size in sizes:
            ds = [d for d in diag if d["size"] == size]
            l1s = [x for x in level1 if x["size"] == size]
            ceil = {"rerank30": _mean([float(d["session_rank"] <= 30) for d in ds]),
                    "rerank100": _mean([float(d["session_rank"] <= 100) for d in ds]),
                    "rerank30+ctx": _mean([float(d["session_rank"] <= 30) for d in ds]),
                    "rerank100+ctx": _mean([float(d["session_rank"] <= 100) for d in ds]),
                    "vote>rerank": _mean([x.get(f"vote@{keep}") for x in l1s])}
            got = {t["strategy"]: t[f"sess@{k}"] for t in table if t["size"] == size}
            log(f"  {size:>7,} messages: flat {got['flat']:.3f}  " + "  ".join(
                f"{s} {got[s]:.3f} (best possible {ceil[s]:.3f})" if ceil.get(s) is not None else f"{s} {got[s]:.3f}"
                for s in rr))

        # which misses did re-ranking rescue, by where flat search ranked the right conversation
        hit = {(r["qid"], r["size"], r["strategy"]): r[f"sess@{k}"] for r in rows}
        ds = [d for d in diag if d["size"] == big]
        log(f"\n== Which questions re-ranking rescued, by where flat search ranked the right conversation ({big:,} messages) ==")
        log(f"  {'flat rank':>11} {'questions':>10}" + "".join(f"{s:>15}" for s in rr))
        rescue = []
        for lo, hi, lab in RANK_BUCKETS:
            grp = [d for d in ds if lo <= d["session_rank"] <= hi]
            if not grp:
                continue
            shares = {s: _mean([hit[(d["qid"], big, s)] for d in grp]) for s in rr}
            rescue.append({"flat_rank": lab, "questions": len(grp), **shares})
            log(f"  {lab:>11} {len(grp):>10}" + "".join(f"{shares[s]:>15.2f}" for s in rr))
        log("  (share of the questions in each row that the strategy gets into the top 5; for rank 1-5, how many it keeps)")
        _write_csv(out_dir / "rescue_by_flat_rank.csv", rescue)

    log(f"\n== Does the first cut keep the right conversation? ({big:,} messages) ==")
    for r in l1_rows:
        if r["size"] == big:
            log(f"  {r['level1']:<12} {r['kept_right_conversation']:.3f}")

    d_big = [d for d in diag if d["size"] == big]
    miss = [d for d in d_big if not d["hit"]]
    out = {"strategies": table, "level1": [r for r in l1_rows if r["size"] == big]}
    log(f"\n== Why flat search missed: {len(miss)} of {len(d_big)} questions at {big:,} messages ==")
    if miss:
        ranks = Counter()
        for d in miss:
            ranks[next(lab for lo, hi, lab in RANK_BUCKETS if lo <= d["session_rank"] <= hi)] += 1
        log("  where the best message from the right conversation ranked:")
        for _, _, lab in RANK_BUCKETS:
            n = ranks.get(lab, 0)
            log(f"    {lab:>11}: {n:>4}  ({n / len(miss):.0%})")
        a_share = np.mean([d["top_assistant"] for d in miss]) / k
        h_share = np.mean([d["history_assistant_share"] for d in miss])
        tw, hw = np.mean([d["top_words"] for d in miss]), np.mean([d["history_words"] for d in miss])
        log(f"  top {k} slots taken by assistant replies: {a_share:.0%} (assistant replies are {h_share:.0%} of the history)")
        log(f"  words per message in the top {k}: {tw:.0f} (history average {hw:.0f})")
        out["miss_ranks"] = dict(ranks)
        out["miss_top_assistant_share"] = round(float(a_share), 3)
        out["miss_top_words"] = round(float(tw), 1)
    no_ov = [d for d in d_big if d["shared_words"] == 0]
    ov = [d for d in d_big if d["shared_words"] > 0]
    if no_ov and ov:
        log(f"  questions sharing no content word with the right message: {len(no_ov)}; "
            f"flat finds {_mean([d['hit'] for d in no_ov]):.2f} of them, vs {_mean([d['hit'] for d in ov]):.2f} "
            "when at least one word is shared")
        out["hit_no_shared_words"] = _mean([d["hit"] for d in no_ov])
        out["hit_shared_words"] = _mean([d["hit"] for d in ov])

    ev_d = [x for d in d_big for x in d.get("evidence_days_before", [])]
    fd = [d["filler_days_before_median"] for d in d_big if d.get("filler_days_before_median") is not None]
    close = [d["filler_as_close_share"] for d in d_big if d.get("filler_as_close_share") is not None]
    after = [d["filler_after_question_share"] for d in d_big if d.get("filler_after_question_share") is not None]
    if ev_d and fd:
        log(f"\n== Dates (checking whether a date filter would be fair) ==")
        log(f"  evidence sessions: median {np.median(ev_d):.0f} days before the question")
        log(f"  filler sessions:   median {np.median(fd):.0f} days before the question; "
            f"{np.mean(after):.0%} dated after the question")
        log(f"  filler dated at least as close to the question as the nearest evidence: {np.mean(close):.0%}")
        log("  (if that last share is small, dates alone separate evidence from filler, and a date filter "
            "would exploit how the histories were built)")
        out["dates"] = {"evidence_median_days": float(np.median(ev_d)), "filler_median_days": float(np.median(fd)),
                        "filler_after_question": round(float(np.mean(after)), 3),
                        "filler_as_close_share": round(float(np.mean(close)), 3)}
    return out


def _rerank_text(pool: Pool, raw, g: int, ctx: bool, max_chars: int) -> str:
    """The text the re-ranker reads for message g: the message, or with ctx its exchange."""
    text = raw.texts[g][:max_chars]
    if not ctx:
        return text
    sess, t = pool.sessions[raw.session[g]], int(raw.turn[g])
    cur = f"{sess.turns[t].role}: {text}"
    if t == 0:
        return cur
    prev = sess.turns[t - 1]
    p = prev.content if len(prev.content) <= CTX_CHARS else "…" + prev.content[-CTX_CHARS:]
    return f"{prev.role}: {p}\n{cur}"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))        # union, in first-seen order
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


SURFACE, INK, INK2, GRID = "#fcfcfb", "#1a1a1a", "#555555", "#e4e4e4"
BLUE, GRAY = "#2a78d6", "#9a9893"


def _label(s: str, keep: int) -> str:
    return {"flat": "all messages (baseline)", "user-only": "user messages only",
            "vote": "chats vote; best message of top 5 chats",
            "summary>raw": f"summaries pick {keep} chats, then messages",
            "vote>raw": f"votes pick {keep} chats, then messages",
            "summary>user": f"summaries pick {keep} chats, then user messages",
            "rerank30": "re-rank the 30 most similar messages",
            "rerank100": "re-rank the 100 most similar messages",
            "vote>rerank": f"votes pick {keep} chats, re-rank their best messages",
            "rerank30+ctx": "re-rank 30, with the previous message",
            "rerank100+ctx": "re-rank 100, with the previous message"}.get(s, s)


def _charts(rows, diag, strategies, sizes, k, out_dir: Path, keep: int = 30) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    big = sizes[-1]
    res = {s: _mean([r[f"sess@{k}"] for r in rows if r["size"] == big and r["strategy"] == s]) for s in strategies}
    order = sorted(strategies, key=lambda s: res[s])
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(order) + 1.4), dpi=160)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    ax.barh(range(len(order)), [res[s] for s in order], height=0.6,
            color=[GRAY if s == "flat" else BLUE for s in order])
    for i, s in enumerate(order):
        ax.text(res[s] + 0.01, i, f"{res[s]:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([_label(s, keep) for s in order], color=INK, fontsize=9.5)
    ax.set_xlim(0, 1.05)
    ax.set_title(f"Right conversation in the top {k} at {big:,} messages, by search strategy",
                 loc="left", fontsize=11.5, color=INK, pad=10)
    ax.set_xlabel("share of questions", color=INK2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out_dir / "strategies.png", dpi=160); plt.close(fig)

    miss = [d for d in diag if d["size"] == big and not d["hit"]]
    if miss:
        labels = [lab for _, _, lab in RANK_BUCKETS[1:]]
        counts = [sum(1 for d in miss if lo <= d["session_rank"] <= hi) for lo, hi, _ in RANK_BUCKETS[1:]]
        fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=160)
        fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
        ax.bar(range(len(labels)), counts, width=0.6, color=BLUE)
        for i, c in enumerate(counts):
            ax.text(i, c + max(counts) * 0.02, str(c), ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, color=INK2)
        ax.set_title(f"Where the right conversation ranked when flat search missed ({len(miss)} questions, {big:,} messages)",
                     loc="left", fontsize=10.5, color=INK, pad=10)
        ax.set_xlabel("rank of the best message from the right conversation", color=INK2)
        ax.set_ylabel("questions", color=INK2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2)
        ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        fig.tight_layout(); fig.savefig(out_dir / "miss_ranks.png", dpi=160); plt.close(fig)
