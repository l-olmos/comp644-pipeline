"""Why does flat search miss as the archive grows? Checks, not fixes.

1. Score gap. The right message's score is the same at every size (same question,
   same message). What changes is the top-5 cutoff: the 5th-best score in the history.
   If the explanation "more competitors, same right answer" holds, the cutoff rises
   with size, and the number of messages scoring above the right one grows roughly in
   proportion to the history (log-log slope near 1).
2. Hubs. In embedding spaces a few vectors tend to be close to almost every query.
   If a handful of messages fill the top 5 for many unrelated questions, misses come
   from that quirk rather than from topic overlap.
3. What wins. For each miss, how similar the winning messages are to the right
   message (near-duplicates vs unrelated), which source and speaker they come from,
   and whether a winner already contains the expected answer (a scoring artifact).
4. A stronger judge (optional). An LLM is shown the 30 most similar messages with
   their previous message and asked to pick 5. If it finds the right conversation
   where the re-ranker did not, the information was in the text and the limit was the
   judge; if it also fails, that supports "the deciding information isn't in the text".

Also writes misses_sample.md: misses printed in full, for reading by hand.
"""
from __future__ import annotations

import json
import random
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
from .formats import build_raw
from .run import select_questions
from .strategies import BLUE, GRAY, GRID, INK, INK2, RANK_BUCKETS, SURFACE, _topk, _words, _write_csv

JUDGE_PROMPT = """Below are numbered messages from one person's past conversations with an AI assistant. \
Each shows its date, who wrote it, and (indented) the message just before it.

Question the person is asking now: {question}

{candidates}

Which messages contain the information needed to answer the question? Reply with the numbers of \
up to 5 messages, most useful first, separated by commas (for example: 12, 3, 27). Reply with numbers only."""


def _source(session_key: str) -> str:
    m = re.match(r"[A-Za-z]+", session_key)
    return m.group(0).lower() if m else "other"


def _answer_in(answer: str, text: str) -> bool | None:
    a = answer.strip().lower()
    if len(a) < 3 or len(a) > 40:
        return None                       # long free-text answers can't be matched as a string
    return a in text.lower()


def _snip(text: str, n: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " …"


def run_why(pool: Pool, sizes: list[int], embedder, ext_dir: Path | None, out_root: Path, cache_dir: Path,
            seed: int = 0, limit: int | None = None, filler: str = "shared", max_chars: int = 2000,
            all_questions: bool = False, judge=None, judge_n: int = 30, judge_limit: int = 120,
            sample: int = 20, k: int = 5, log=print) -> Path:
    t_start = time.time()
    sizes = sorted(sizes)
    big = sizes[-1]
    questions = pool.questions[:limit] if limit else pool.questions
    has_ext = ext_dir is not None and (ext_dir / "facts.jsonl").exists()
    questions, *_ = select_questions(questions, ext_dir if has_ext else None, has_ext, all_questions, log)
    histories = build_all(pool, questions, sizes, seed, filler)
    needed = sorted({key for h in histories.values() for key in h[big]})
    log(f"{len(questions)} questions, sizes {sizes}; {len(needed):,} sessions")

    raw = build_raw(pool, needed, "all")
    raw.vectors, _ = embed_cached(embedder, raw.texts, cache_dir, "raw", log=log, max_chars=max_chars)
    code_of = {key: i for i, key in enumerate(needed)}
    raw_code = np.fromiter((code_of[s] for s in raw.session), dtype=np.int64, count=len(raw.session))
    role = [pool.sessions[s].turns[t].role for s, t in zip(raw.session, raw.turn)]
    qvecs = embedder.embed_queries([q.question for q in questions])
    rng = np.random.default_rng(seed)

    out_dir = out_root / datetime.now().strftime("why-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    gap_rows, miss_rows, top_slots = [], [], defaultdict(list)     # top_slots: message -> questions
    judge_pool = []
    for qi, q in enumerate(questions):
        qv = qvecs[qi]
        ev_codes = {code_of[key] for key in q.evidence_keys}
        q_words = _words(q.question)
        for size in sizes:
            idx = np.concatenate([raw.by_session[key] for key in histories[q.qid][size] if key in raw.by_session])
            scores = raw.vectors[idx] @ qv
            codes = raw_code[idx]
            in_ev = np.isin(codes, list(ev_codes))
            ev_pos = np.flatnonzero(in_ev)
            best_ev = ev_pos[np.argmax(scores[ev_pos])]
            right = float(scores[best_ev])
            top = _topk(scores, k)
            cutoff = float(scores[top[-1]])
            above = int((scores > right).sum())
            hit = bool(in_ev[top].any())
            gap_rows.append({"qid": q.qid, "qtype": q.qtype, "size": size, "messages": len(idx),
                             "right_score": round(right, 4), "cutoff_score": round(cutoff, 4),
                             "gap": round(right - cutoff, 4), "messages_above_right": above, "hit": hit})
            if size != big:
                continue
            for p in top:
                top_slots[int(idx[p])].append(qi)
            if above < judge_n:
                judge_pool.append((qi, idx, scores, hit))
            if hit:
                continue
            g_right = int(idx[best_ev])
            rv = raw.vectors[g_right]
            winners = [int(idx[p]) for p in top]
            rand = idx[rng.choice(len(idx), size=min(500, len(idx)), replace=False)]
            miss_rows.append({
                "qid": q.qid, "qtype": q.qtype, "question": q.question, "answer": q.answer,
                "rank_of_right": above + 1, "right_score": round(right, 4), "cutoff_score": round(cutoff, 4),
                "right_message": g_right,
                "winner_similarity_to_right": [round(float(raw.vectors[w] @ rv), 4) for w in winners],
                "random_similarity_to_right": round(float((raw.vectors[rand] @ rv).mean()), 4),
                "winner_roles": [role[w] for w in winners],
                "winner_sources": [_source(raw.session[w]) for w in winners],
                "winner_shares_question_word": [bool(q_words & _words(raw.texts[w])) for w in winners],
                "right_shares_question_word": bool(q_words & _words(raw.texts[g_right])),
                "winner_contains_answer": [_answer_in(q.answer, raw.texts[w]) for w in winners],
                "winners": winners,
            })
        if (qi + 1) % 100 == 0 or qi + 1 == len(questions):
            log(f"  {qi + 1}/{len(questions)} questions")

    with (out_dir / "misses.jsonl").open("w", encoding="utf-8") as f:
        for m in miss_rows:
            f.write(json.dumps(m) + "\n")
    with (out_dir / "score_gap.jsonl").open("w", encoding="utf-8") as f:
        for r in gap_rows:
            f.write(json.dumps(r) + "\n")

    summary = {}
    summary["score_gap"] = _report_gap(gap_rows, sizes, out_dir, log)
    summary["hubs"] = _report_hubs(top_slots, questions, raw, role, len(questions), k, out_dir, log)
    summary["winners"] = _report_winners(miss_rows, pool, raw, big, log)
    _write_sample(miss_rows, pool, raw, role, sample, seed, out_dir)
    log(f"\n{min(sample, len(miss_rows))} misses written out in full for reading: {out_dir / 'misses_sample.md'}")
    if judge is not None:
        summary["judge"] = _run_judge(judge, judge_pool, questions, pool, raw, role, code_of, judge_n,
                                      judge_limit, seed, k, out_dir, log)
    meta = {"chatscale_version": __version__, "finished": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.time() - t_start, 1), "n_questions": len(questions), "sizes": sizes,
            "k": k, "seed": seed, "filler": filler, "filler_source": pool.filler_source, "embedder": embedder.model_id,
            "judge": getattr(judge, "model", None), "summary": summary}
    (out_dir / "why_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _chart_gap(gap_rows, sizes, k, out_dir)
    log(f"done in {meta['wall_seconds']}s -> {out_dir}")
    return out_dir


def _report_gap(rows, sizes, out_dir, log) -> dict:
    out = []
    log("\n== 1. Score gap: the right message's score stays put; does the top-5 cutoff rise? ==")
    log(f"{'size':>9} {'found':>7} {'right score':>12} {'top-5 cutoff':>13} {'gap':>8} {'msgs above right':>17}")
    for size in sizes:
        rs = [r for r in rows if r["size"] == size]
        row = {"size": size, "found": round(float(np.mean([r["hit"] for r in rs])), 3),
               "median_right_score": round(float(np.median([r["right_score"] for r in rs])), 4),
               "median_cutoff": round(float(np.median([r["cutoff_score"] for r in rs])), 4),
               "median_gap": round(float(np.median([r["gap"] for r in rs])), 4),
               "median_messages_above_right": float(np.median([r["messages_above_right"] for r in rs])),
               "mean_messages_above_right": round(float(np.mean([r["messages_above_right"] for r in rs])), 1),
               "mean_messages": round(float(np.mean([r["messages"] for r in rs])))}
        out.append(row)
        log(f"{size:>9,} {row['found']:>7.3f} {row['median_right_score']:>12.4f} {row['median_cutoff']:>13.4f} "
            f"{row['median_gap']:>8.4f} {row['median_messages_above_right']:>17,.0f}")
    _write_csv(out_dir / "score_gap_by_size.csv", out)
    res = {"by_size": out}
    if len(sizes) >= 2:
        # per question: how fast does the count of messages above the right one grow with history size?
        slopes = []
        by_q = defaultdict(dict)
        for r in rows:
            by_q[r["qid"]][r["size"]] = r
        for qid, d in by_q.items():
            pts = [(np.log(d[s]["messages"]), np.log(d[s]["messages_above_right"])) for s in sizes
                   if d[s]["messages_above_right"] > 0]
            if len(pts) >= 2:
                slopes.append(np.polyfit(*zip(*pts), 1)[0])
        if slopes:
            res["median_growth_slope"] = round(float(np.median(slopes)), 3)
            log(f"  messages above the right one grow with history size at a median log-log slope of "
                f"{np.median(slopes):.2f} over {len(slopes)} questions")
            log("  (1.0 = in proportion to the history: a fixed share of all messages beats the right one,"
                " so more history means proportionally more competitors)")
    spread = defaultdict(set)
    for r in rows:
        spread[r["qid"]].add(r["right_score"])
    res["right_score_constant"] = all(len(v) == 1 for v in spread.values())
    log(f"  right score identical at every size for every question: {res['right_score_constant']}")
    return res


def _report_hubs(top_slots, questions, raw, role, n_q, k, out_dir, log) -> dict:
    counts = Counter({g: len(qs) for g, qs in top_slots.items()})
    slots = sum(counts.values())
    k_occ = np.array(list(counts.values()))
    hub_thresh = 5
    hub_slots = int(k_occ[k_occ >= hub_thresh].sum())
    log(f"\n== 2. Hubs: do a few messages fill the top {k} for many questions? (largest size) ==")
    log(f"  {slots:,} top-{k} slots over {n_q} questions are filled by {len(counts):,} distinct messages")
    log(f"  messages in the top {k} of {hub_thresh}+ questions: {int((k_occ >= hub_thresh).sum())}, "
        f"taking {hub_slots / slots:.1%} of all slots")
    rows = []
    for g, c in counts.most_common(15):
        qs = top_slots[g]
        shared = np.mean([bool(_words(questions[qi].question) & _words(raw.texts[g])) for qi in qs])
        types = Counter(questions[qi].qtype for qi in qs).most_common(2)
        rows.append({"message": g, "questions": c, "role": role[g], "source": _source(raw.session[g]),
                     "share_of_its_questions_sharing_a_word": round(float(shared), 2),
                     "main_question_types": "; ".join(f"{t} ({n})" for t, n in types),
                     "words": len(raw.texts[g].split()), "text": _snip(raw.texts[g], 160)})
    _write_csv(out_dir / "hubs.csv", rows)
    log("  most frequent (questions, speaker, shares a word with its questions, text):")
    for r in rows[:8]:
        log(f"    {r['questions']:>3}  {r['role']:<9} {r['share_of_its_questions_sharing_a_word']:.0%}  {r['text'][:90]}")
    log("  (with shared filler, messages on a common topic repeat legitimately across questions on that topic;"
        " a hub is suspicious when it shares no words with most of its questions)")
    return {"distinct": len(counts), "slots": slots, "hub_messages": int((k_occ >= hub_thresh).sum()),
            "hub_slot_share": round(hub_slots / slots, 4), "top": rows[:15]}


def _report_winners(misses, pool, raw, big, log) -> dict:
    log(f"\n== 3. What beats the right message ({len(misses)} misses at {big:,} messages) ==")
    if not misses:
        return {}
    w_sim = np.array([s for m in misses for s in m["winner_similarity_to_right"]])
    r_sim = np.array([m["random_similarity_to_right"] for m in misses])
    roles = Counter(r for m in misses for r in m["winner_roles"])
    srcs = Counter(s for m in misses for s in m["winner_sources"])
    right_srcs = Counter(_source(raw.session[m["right_message"]]) for m in misses)
    shares = np.mean([x for m in misses for x in m["winner_shares_question_word"]])
    contains = [x for m in misses for x in m["winner_contains_answer"] if x is not None]
    any_contains = [any(x for x in m["winner_contains_answer"] if x) for m in misses
                    if any(x is not None for x in m["winner_contains_answer"])]
    log(f"  similarity of winners to the right message: median {np.median(w_sim):.3f} "
        f"(a random message from the same history: {np.median(r_sim):.3f})")
    log(f"  winners that are close to the right message (similarity > 0.8): {np.mean(w_sim > 0.8):.0%}")
    log(f"  winners sharing a content word with the question: {shares:.0%}")
    log(f"  winner speakers: " + ", ".join(f"{r} {n / sum(roles.values()):.0%}" for r, n in roles.most_common()))
    log(f"  winner sources (session id prefix): " + ", ".join(
        f"{s} {n / sum(srcs.values()):.0%}" for s, n in srcs.most_common(5)))
    log(f"  sources of the right messages, for comparison: " + ", ".join(
        f"{s} {n / sum(right_srcs.values()):.0%}" for s, n in right_srcs.most_common(5)))
    if any_contains:
        log(f"  misses where a winner already contains the expected answer text: "
            f"{sum(any_contains)} of {len(any_contains)} checkable ({np.mean(any_contains):.0%}) "
            "-> possibly not real misses")
    return {"winner_similarity_median": round(float(np.median(w_sim)), 4),
            "random_similarity_median": round(float(np.median(r_sim)), 4),
            "winner_close_share": round(float(np.mean(w_sim > 0.8)), 4),
            "winner_shares_word": round(float(shares), 4), "roles": dict(roles), "sources": dict(srcs),
            "right_sources": dict(right_srcs),
            "misses_with_answer_in_winner": int(sum(any_contains)), "checkable": len(any_contains)}


def _context(pool, raw, g, chars=200) -> str:
    sess, t = pool.sessions[raw.session[g]], int(raw.turn[g])
    if t == 0:
        return ""
    prev = sess.turns[t - 1]
    return f"{prev.role}: {_snip(prev.content, chars)}"


def _write_sample(misses, pool, raw, role, n, seed, out_dir) -> None:
    pick = random.Random(seed).sample(misses, min(n, len(misses)))
    lines = ["# Misses at the largest size, for reading by hand", "",
             "Each entry: the question, the expected answer, the right message (with the message before it), "
             "and the 5 messages that ranked above it.", ""]
    for i, m in enumerate(pick, 1):
        g = m["right_message"]
        lines += [f"## {i}. {m['question']}", "",
                  f"*Type:* {m['qtype']} · *expected answer:* {m['answer']} · *right message ranked:* "
                  f"{m['rank_of_right']:,} · *score* {m['right_score']:.3f} vs top-5 cutoff {m['cutoff_score']:.3f}", "",
                  f"**Right message** ({role[g]}, {raw.session[g]}, {pool.sessions[raw.session[g]].date}):", ""]
        ctx = _context(pool, raw, g, 300)
        if ctx:
            lines.append(f"> *before:* {ctx}")
        lines += [f"> {_snip(raw.texts[g], 600)}", "", "**What ranked above it:**", ""]
        for j, w in enumerate(m["winners"]):
            flag = " **(contains the expected answer)**" if m["winner_contains_answer"][j] else ""
            lines.append(f"{j + 1}. ({role[w]}, {raw.session[w]}, similarity to right message "
                         f"{m['winner_similarity_to_right'][j]:.2f}){flag}: {_snip(raw.texts[w], 300)}")
        lines.append("")
    (out_dir / "misses_sample.md").write_text("\n".join(lines), encoding="utf-8")


def _run_judge(client, judge_pool, questions, pool, raw, role, code_of, n, limit, seed, k, out_dir, log) -> dict:
    """Show an LLM the n most similar messages (with the message before each) and let it pick k."""
    random.Random(seed).shuffle(judge_pool)
    judge_pool = judge_pool[:limit]
    log(f"\n== 4. A stronger judge: {getattr(client, 'model', 'LLM')} picks {k} of the {n} most similar messages ==")
    log(f"  {len(judge_pool)} questions whose right conversation is among the {n} candidates "
        f"(random sample, so this is the share it gets right when the answer is available)")
    results = []
    t0 = time.time()
    with (out_dir / "judge.jsonl").open("w", encoding="utf-8") as f:
        for j, (qi, idx, scores, flat_hit) in enumerate(judge_pool):
            q = questions[qi]
            ev_codes = {code_of[key] for key in q.evidence_keys}
            cand = [int(idx[p]) for p in _topk(scores, n)]
            order = list(range(len(cand)))
            random.Random(seed + qi).shuffle(order)         # hide the similarity order from the judge
            shown = [cand[i] for i in order]
            blocks = []
            for num, g in enumerate(shown, 1):
                ctx = _context(pool, raw, g, 200)
                date = pool.sessions[raw.session[g]].date[:10]
                blocks.append(f"[{num}] ({date}) {role[g]}: {_snip(raw.texts[g], 500)}"
                              + (f"\n      before -> {ctx}" if ctx else ""))
            prompt = JUDGE_PROMPT.format(question=q.question, candidates="\n\n".join(blocks))
            try:
                reply = client.chat([{"role": "user", "content": prompt}], max_tokens=40)
            except Exception as e:                           # keep going; report how many failed
                reply = f"ERROR {e}"
            nums = []
            for x in re.findall(r"\d+", reply):
                x = int(x)
                if 1 <= x <= len(shown) and x not in nums:
                    nums.append(x)
            picked = [shown[x - 1] for x in nums[:k]]
            hit = any(code_of[raw.session[g]] in ev_codes for g in picked)
            rec = {"qid": q.qid, "qtype": q.qtype, "judge_hit": hit, "flat_hit": flat_hit,
                   "picked": len(picked), "reply": reply[:200]}
            f.write(json.dumps(rec) + "\n")
            results.append(rec)
            if (j + 1) % 20 == 0 or j + 1 == len(judge_pool):
                el = time.time() - t0
                log(f"  {j + 1}/{len(judge_pool)} judged ({el / (j + 1):.1f} s each)")
    if not results:
        return {}
    jh = np.mean([r["judge_hit"] for r in results])
    fh = np.mean([r["flat_hit"] for r in results])
    near = [r for r in results if not r["flat_hit"]]
    unparsed = sum(1 for r in results if r["picked"] == 0)
    log(f"  judge finds the right conversation: {jh:.2f}   (flat search on the same questions: {fh:.2f})")
    if near:
        log(f"  on the {len(near)} that flat search missed (answer at rank 6-{n}): judge finds "
            f"{np.mean([r['judge_hit'] for r in near]):.2f}")
    if unparsed:
        log(f"  replies without usable numbers: {unparsed}")
    log("  (to compare with a re-ranker of the same candidates: its result divided by its best possible)")
    return {"n": len(results), "judge_hit": round(float(jh), 4), "flat_hit_same_questions": round(float(fh), 4),
            "judge_hit_on_flat_misses": round(float(np.mean([r["judge_hit"] for r in near])), 4) if near else None,
            "unparsed": unparsed}


def _chart_gap(rows, sizes, k, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    for key, color, label in (("cutoff_score", BLUE, f"top-{k} cutoff (5th best score)"),
                              ("right_score", GRAY, "the right message's score")):
        med = [np.median([r[key] for r in rows if r["size"] == s]) for s in sizes]
        lo = [np.percentile([r[key] for r in rows if r["size"] == s], 25) for s in sizes]
        hi = [np.percentile([r[key] for r in rows if r["size"] == s], 75) for s in sizes]
        ax.fill_between(sizes, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(sizes, med, color=color, linewidth=2, marker="o", markersize=6)
        ax.annotate(label, (sizes[-1], med[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s // 1000}K" if s >= 1000 else str(s) for s in sizes])
    ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 4.5)
    ax.set_title("The right answer's score stays put while the bar for the top 5 rises",
                 loc="left", fontsize=11.5, color=INK, pad=10)
    ax.set_xlabel("messages in history (log scale)", color=INK2)
    ax.set_ylabel("similarity to the question (median, middle half shaded)", color=INK2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out_dir / "score_gap.png", dpi=160); plt.close(fig)
