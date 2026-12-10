"""Thread links on the paper set (plan: claude/thread-links-plan.md, fixed before running).

For each multi-session question and history size, each evidence session in turn is the seed; every other
session in that question's history is ranked; targets are the question's other evidence sessions.

Methods: A centroid-all, B centroid-user, C pairs-user (best match per seed user message, mean of best 3),
D lexical (hashed bag of words, centroid of user messages). Random = k/(n-1).

Before linking, flat raw search on the 398 questions must reproduce the earlier numbers, which checks that the
cached vectors line up with their texts (the model can't run here to re-embed a sample).

Usage: python thread_links.py DATA.json CACHE_DIR OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from chatscale.archive import build_all, filler_order   # noqa: E402
from chatscale.data import load_pool              # noqa: E402
from chatscale.embed import EmbedCache, HashEmbedder, _key   # noqa: E402

SIZES = [1000, 10000, 50000, 100000]
EXPECTED_FLAT = {1000: 0.920, 10000: 0.766, 50000: 0.575, 100000: 0.460}
METHODS = ["A_centroid_all", "B_centroid_user", "C_pairs_user", "D_lexical_user"]
KS = (5, 10)
TOP_PAIRS = 3


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def unit(x):
    x = np.asarray(x, np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1
    return x / n


class Store:
    """Message vectors for a set of sessions, kept per session."""

    def __init__(self, pool, keys, cache):
        self.pool = pool
        self.msg_vec, self.user_vec, self.user_lex = {}, {}, {}
        hasher = HashEmbedder()
        for k in keys:
            turns = pool.sessions[k].turns
            texts = [t.content for t in turns]
            rows = [cache.index[_key(t[:2000] if t.strip() else "(empty)")] for t in texts]
            v = cache.vecs[rows]
            self.msg_vec[k] = v
            umask = np.array([t.role == "user" for t in turns])
            self.user_vec[k] = v[umask]
            utexts = [t.content for t in turns if t.role == "user"]
            self.user_lex[k] = hasher.embed_docs(utexts) if utexts else np.zeros((0, hasher.dim), np.float32)
        dim = next(iter(self.msg_vec.values())).shape[1]
        z = np.zeros(dim, np.float32)
        self.cent_all = {k: unit(v.mean(0)) for k, v in self.msg_vec.items()}
        self.cent_user = {k: (unit(v.mean(0)) if len(v) else z) for k, v in self.user_vec.items()}
        zl = np.zeros(hasher.dim, np.float32)
        self.cent_lex = {k: (unit(v.mean(0)) if len(v) else zl) for k, v in self.user_lex.items()}


class Block:
    """Candidates stacked for fast scoring: centroids plus concatenated user messages with session starts."""

    def __init__(self, st: Store, keys):
        self.keys = list(keys)
        self.A = np.stack([st.cent_all[k] for k in self.keys])
        self.B = np.stack([st.cent_user[k] for k in self.keys])
        self.D = np.stack([st.cent_lex[k] for k in self.keys])
        counts = np.array([len(st.user_vec[k]) for k in self.keys])
        self.has_user = counts > 0
        self.U = np.concatenate([st.user_vec[k] for k in self.keys if len(st.user_vec[k])])
        self.starts = np.concatenate([[0], np.cumsum(counts[self.has_user])[:-1]]).astype(np.int64)

    def pair_scores(self, S):
        """S: seed user vectors (s x d). Returns one score per candidate: mean of the best TOP_PAIRS of
        (each seed message's best match inside the candidate's user messages)."""
        out = np.full(len(self.keys), -np.inf, np.float32)
        if len(S) == 0:
            return out
        sims = S @ self.U.T                                   # s x M
        best = np.maximum.reduceat(sims, self.starts, axis=1)  # s x n_with_user
        t = min(TOP_PAIRS, len(S))
        top = -np.sort(-best, axis=0)[:t]
        out[self.has_user] = top.mean(0)
        return out


def seed_pair_scores_vs_sessions(st: Store, S, keys):
    out = []
    for k in keys:
        U = st.user_vec[k]
        if len(S) == 0 or len(U) == 0:
            out.append(-np.inf); continue
        best = (S @ U.T).max(1)
        t = min(TOP_PAIRS, len(S))
        out.append(float(np.sort(best)[::-1][:t].mean()))
    return np.array(out, np.float32)


def flat_check(pool, H, st, qvecs, questions):
    """Flat raw search (top 5 messages, any from an evidence session). Must match the earlier run."""
    res = {}
    for size in SIZES:
        hits = []
        for q, qv in zip(questions, qvecs):
            keys = H[q.qid][size]
            V = np.concatenate([st.msg_vec[k] for k in keys])
            owner = np.concatenate([np.full(len(st.msg_vec[k]), i) for i, k in enumerate(keys)])
            s = V @ qv
            top = np.argpartition(-s, 5)[:5]
            ev = set(range(len(q.evidence_keys)))   # evidence keys come first in each history
            assert keys[:len(q.evidence_keys)] == q.evidence_keys
            hits.append(any(owner[i] in ev for i in top))
        res[size] = round(float(np.mean(hits)), 3)
        log(f"flat check {size:>6}: {res[size]:.3f} (earlier {EXPECTED_FLAT[size]:.3f})")
    return res


def query_vectors(questions, cache_dir: Path):
    with np.load(cache_dir / "queries-BAAI_bge-small-en-v1.5.npz", allow_pickle=False) as z:
        have = dict(zip(z["keys"].tolist(), z["vecs"]))
    keys = [hashlib.sha1(q.question.encode()).hexdigest()[:24] for q in questions]
    missing = [k for k in keys if k not in have]
    if missing:
        raise SystemExit(f"{len(missing)} question vectors missing from the cache")
    return np.stack([have[k] for k in keys])


def sign_flip_p(diff, n=10000, seed=0):
    diff = np.asarray(diff, float)
    obs = abs(diff.mean())
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n, len(diff)))
    null = np.abs((flips * diff).mean(1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


def main():
    data, cache_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pool = load_pool([data])
    cache = EmbedCache(cache_dir, "BAAI/bge-small-en-v1.5-c2000")
    log(f"{len(pool.sessions):,} sessions, {len(pool.questions)} questions, {len(cache.index):,} cached vectors")

    H = build_all(pool, pool.questions, SIZES, 0, "shared")
    needed = sorted({k for h in H.values() for k in h[SIZES[-1]]})
    st = Store(pool, needed, cache)
    log(f"store built for {len(needed):,} sessions ({time.time() - t0:.0f} s)")

    # ---- check the vectors against the earlier run
    check_qs = [q for q in pool.questions if q.qtype != "knowledge-update"]
    assert len(check_qs) == 398, len(check_qs)
    flat = flat_check(pool, H, st, query_vectors(check_qs, cache_dir), check_qs)
    bad = {s: v for s, v in flat.items() if abs(v - EXPECTED_FLAT[s]) > 0.01}
    if bad:
        raise SystemExit(f"Flat check does NOT match the earlier run at {bad}; vectors can't be trusted. Stopping.")
    log("flat check matches the earlier run at every size")

    # ---- linking
    ms = [q for q in pool.questions if q.qtype == "multi-session"]
    order_all = filler_order(pool, ms[0], 0, "shared")
    rows = []
    for size in SIZES:
        t1 = time.time()
        # longest filler prefix any question uses at this size
        L = max(len(H[q.qid][size]) - len(q.evidence_keys) for q in ms)
        filler = order_all[:L]
        blk = Block(st, filler)
        for q in ms:
            ev = q.evidence_keys
            n_fill = len(H[q.qid][size]) - len(ev)
            assert H[q.qid][size][len(ev):] == filler[:n_fill]
            for si, seed in enumerate(ev):
                others = [k for k in ev if k != seed]
                n_cand = n_fill + len(others)
                row = {"qid": q.qid, "size": size, "seed": seed, "n_targets": len(others), "n_cand": n_cand}
                for m in METHODS:
                    if m == "C_pairs_user":
                        S = st.user_vec[seed]
                        fs = blk.pair_scores(S)[:n_fill]
                        ts = seed_pair_scores_vs_sessions(st, S, others)
                    else:
                        attr = {"A_centroid_all": ("A", st.cent_all), "B_centroid_user": ("B", st.cent_user),
                                "D_lexical_user": ("D", st.cent_lex)}[m]
                        M, cents = getattr(blk, attr[0]), attr[1]
                        sv = cents[seed]
                        fs = (M[:n_fill] @ sv)
                        ts = np.array([float(cents[k] @ sv) for k in others], np.float32)
                    # rank of each target among all candidates (filler + other targets); ties counted against
                    ranks = []
                    for j, tsc in enumerate(ts):
                        better = int(np.sum(fs >= tsc)) + int(np.sum(np.delete(ts, j) > tsc))
                        ranks.append(better + 1 if np.isfinite(tsc) else n_cand)
                    ranks = np.array(ranks)
                    for k in KS:
                        row[f"{m}_R@{k}"] = float(np.mean(ranks <= k))
                    row[f"{m}_any@5"] = float(np.any(ranks <= 5))
                    row[f"{m}_best_rank"] = int(ranks.min())
                for k in KS:
                    row[f"random_R@{k}"] = min(1.0, k / max(n_cand, 1))
                rows.append(row)
        log(f"size {size:>6}: {len(filler):,} filler sessions, done in {time.time() - t1:.0f} s")

    with open(out / "links_per_seed.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # ---- summary: average over seeds within a question, then over questions
    summary, perq = {}, {}
    for size in SIZES:
        rs = [r for r in rows if r["size"] == size]
        by_q = {}
        for r in rs:
            by_q.setdefault(r["qid"], []).append(r)
        cols = [f"{m}_R@{k}" for m in METHODS for k in KS] + [f"{m}_any@5" for m in METHODS] + \
               [f"random_R@{k}" for k in KS]
        qmeans = {c: np.array([np.mean([r[c] for r in v]) for v in by_q.values()]) for c in cols}
        perq[size] = qmeans
        summary[size] = {c: round(float(v.mean()), 4) for c, v in qmeans.items()}
        summary[size]["n_questions"] = len(by_q)
        summary[size]["n_seeds"] = len(rs)
        summary[size]["median_candidates"] = int(np.median([r["n_cand"] for r in rs]))

    tests = {}
    for size in SIZES:
        P = perq[size]
        best_emb = max(["A_centroid_all", "B_centroid_user", "C_pairs_user"], key=lambda m: P[f"{m}_R@5"].mean())
        for a, b in [("C_pairs_user", "B_centroid_user"), ("B_centroid_user", "A_centroid_all"),
                     (best_emb, "D_lexical_user")]:
            d = P[f"{a}_R@5"] - P[f"{b}_R@5"]
            tests[f"{size}: {a} - {b}"] = {"diff_R@5": round(float(d.mean()), 4), "p": round(sign_flip_p(d), 4),
                                            "better_q": int((d > 0).sum()), "worse_q": int((d < 0).sum())}

    result = {"flat_check": flat, "summary": summary, "tests": tests,
              "seconds": round(time.time() - t0, 1)}
    (out / "links_summary.json").write_text(json.dumps(result, indent=1))
    for size in SIZES:
        s = summary[size]
        log(f"{size:>6} (median {s['median_candidates']} candidates): " + "  ".join(
            f"{m.split('_')[0]} {s[f'{m}_R@5']:.3f}/{s[f'{m}_R@10']:.3f}" for m in METHODS) +
            f"  random {s['random_R@5']:.4f}")
    for k, v in tests.items():
        log(k, v)


if __name__ == "__main__":
    main()
