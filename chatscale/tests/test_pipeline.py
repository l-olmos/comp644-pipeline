"""End-to-end test on synthetic data: extract (mock LLM) -> pack -> fetch -> run -> report."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import make_fixture  # noqa: E402

from chatscale.archive import build_histories
from chatscale.cli import main
from chatscale.data import load_pool
from chatscale.extract import parse_facts


def test_end_to_end(tmp_path):
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    sizes = "200,1000,5000"

    pool = load_pool([data])
    assert len(pool.questions) == 29                 # abstention question dropped
    q = pool.questions[0]
    h = build_histories(pool, q, [200, 1000, 5000])
    assert set(h[200]) <= set(h[1000]) <= set(h[5000])          # nested
    assert all(k in h[200] for k in q.evidence_keys)            # evidence always present
    msgs = lambda keys: sum(pool.sessions[k].n_messages for k in keys)
    assert msgs(h[200]) >= 200 and msgs(h[5000]) >= 5000

    ext = tmp_path / "ext"
    main(["extract", "--data", str(data), "--sizes", sizes, "--endpoint", "mock", "--extractions", str(ext)])
    # resuming does nothing new
    main(["extract", "--data", str(data), "--sizes", sizes, "--endpoint", "mock", "--extractions", str(ext)])
    n_lines = sum(1 for _ in (ext / "facts.jsonl").open())
    keys = {json.loads(l)["session"] for l in (ext / "facts.jsonl").open()}
    assert n_lines == len(keys)

    bundle = tmp_path / "b.tar.gz"
    main(["pack", "--extractions", str(ext), "--out", str(bundle)])
    ext2 = tmp_path / "ext2"
    main(["fetch", str(bundle), "--extractions", str(ext2)])

    out = tmp_path / "results"
    main(["run", "--data", str(data), "--sizes", sizes, "--extractions", str(ext2), "--embedder", "hash",
          "--out", str(out), "--cache", str(tmp_path / "cache")])
    run_dir = next(out.iterdir())
    rows = list(csv.DictReader((run_dir / "summary.csv").open()))
    assert len(rows) == 3 * 4
    for r in rows:
        assert 0 <= float(r["sess_any@5"]) <= 1
        if r["format"] == "summary":
            assert r["turn_any@5"] == ""
    raw_small = next(r for r in rows if r["format"] == "raw" and r["size"] == "200")
    raw_big = next(r for r in rows if r["format"] == "raw" and r["size"] == "5000")
    assert float(raw_big["mean_index_mb"]) > float(raw_small["mean_index_mb"])
    assert (run_dir / "scaling.png").exists() and (run_dir / "report.md").exists()


def test_parse_facts_tolerates_messy_output():
    # line format, the one the prompt asks for
    raw = ("Here are the facts:\n"
           "[3] The user has a cat named Mira.\n"
           "- [1] The user lives in Denver.\n"
           "2. [4] The assistant recommended a vet on Pine Street.\n"
           "[99] The user owns a red bicycle.\n"
           "The user likes oolong tea.\n"
           "[1] The user adopted a beagle named Pretzel in 2019.\n"      # the prompt's own example, echoed
           "NONE\n")
    facts = parse_facts(raw, n_turns=4, roles=["user", "assistant", "user", "assistant"])
    assert [f["turn"] for f in facts] == [2, 0, 3, None, None]
    assert facts[0] == {"fact": "The user has a cat named Mira.", "turn": 2, "speaker": "user"}
    assert facts[2]["speaker"] == "assistant"
    assert facts[4]["fact"] == "The user likes oolong tea."
    assert parse_facts("NONE", 4) == [] and parse_facts("[]", 4) == []

    # JSON is still accepted
    raw = 'Sure!\n```json\n[{"turn": 3, "speaker": "user", "fact": "The user has a cat."}, "a bare string fact", {"turn": 99, "fact": "The user is 40."}]\n```'
    facts = parse_facts(raw, n_turns=4)
    assert facts[0] == {"fact": "The user has a cat.", "turn": 2, "speaker": "user"}
    assert facts[1]["turn"] is None and facts[2]["turn"] is None


def test_prompts_share_a_prefix_and_stale_extractions_are_set_aside(tmp_path):
    from chatscale.extract import (MockClient, facts_prompt, load_extractions, prompt_hash,
                                   run_extraction, summary_prompt)
    from chatscale.prompttest import run_prompt_test
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data), n_questions=12, n_filler=80)
    pool = load_pool([data])
    s = pool.sessions[pool.questions[0].evidence_keys[0]]
    a, b = summary_prompt(s), facts_prompt(s, "both")
    shared = len(a) - len(a.split("\n\nTask:")[1]) - len("\n\nTask:")
    assert a[:shared] == b[:shared] and "[3] user:" in a[:shared]      # same prefix -> server can reuse it
    assert prompt_hash("both") != prompt_hash("user")

    quiet = lambda m: None
    res = run_prompt_test(pool, MockClient(), n=12, workers=2, log=quiet)
    assert set(res) == {"both", "user"}
    assert res["both"]["cited"]["user"][0] == res["both"]["cited"]["user"][1] > 0   # mock cites every evidence turn

    ext = tmp_path / "ext"
    keys = sorted(pool.sessions)[:10]
    run_extraction(pool, keys, ext, MockClient(), log=quiet, variant="both")
    run_extraction(pool, keys[:4], ext, MockClient(), log=quiet, variant="user")   # different prompt
    summaries, facts, meta = load_extractions(ext)
    assert len(summaries) == 4 and meta["facts_variant"] == "user"
    assert any(p.name.startswith("old-") for p in ext.iterdir())


def test_shared_filler_needs_far_fewer_sessions(tmp_path):
    from chatscale.archive import build_all
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    pool = load_pool([data])
    union = lambda mode: {k for h in build_all(pool, pool.questions, [2000], 0, mode).values() for k in h[2000]}
    shared, per_q = union("shared"), union("per-question")
    assert len(shared) < len(per_q) / 2
    for q in pool.questions:                       # evidence is still always present
        assert set(q.evidence_keys) <= shared


def test_embed_cache_resumes_survives_crashes_and_detects_damage(tmp_path):
    import numpy as np
    import pytest
    from chatscale.embed import HashEmbedder, embed_cached

    class Counting(HashEmbedder):
        calls = 0
        def embed_docs(self, texts):
            Counting.calls += len(texts)
            return super().embed_docs(texts)

    emb = Counting(dim=32)
    texts = [f"message number {i} about topic {i % 7}" for i in range(300)] + ["dup", "dup", ""]
    quiet = lambda m: None
    v1, s1 = embed_cached(emb, texts, tmp_path, "t", log=quiet, chunk=50, verify=0)
    assert v1.shape == (303, 32) and len(s1) == 303
    assert Counting.calls == 302                                  # "dup" embedded once
    assert np.allclose(v1[300], v1[301])

    v2, _ = embed_cached(emb, texts, tmp_path, "t", log=quiet, chunk=50, verify=0)
    assert Counting.calls == 302 and np.allclose(v1, v2)          # fully cached

    # a crash mid-write leaves a temporary file and a truncated chunk: both are ignored, nothing shifts
    store = next(tmp_path.iterdir())
    (store / "chunk-99999999999999999999-1.tmp.npz").write_bytes(b"half a file")
    (store / "chunk-99999999999999999999-2.npz").write_bytes(b"PK\x03\x04 truncated")
    v3, _ = embed_cached(emb, texts + ["brand new text"], tmp_path, "t", log=quiet, chunk=50, verify=0)
    assert Counting.calls == 303 and np.allclose(v1, v3[:303])
    assert np.allclose(v3[303], HashEmbedder(dim=32).embed_docs(["brand new text"])[0])

    # the self-check passes on a healthy cache ...
    msgs = []
    embed_cached(HashEmbedder(dim=32), texts, tmp_path, "t", log=msgs.append, verify=64)
    assert any("cache check passed" in m for m in msgs)
    # ... and stops the run when stored vectors no longer belong to their texts
    first = sorted(store.glob("chunk-0*.npz"))[0]
    with np.load(first) as z:
        keys, vecs, secs = z["keys"], z["vecs"], z["secs"]
    np.savez(first, keys=keys, vecs=np.roll(vecs, 1, axis=0), secs=secs)
    with pytest.raises(SystemExit, match="cache check FAILED"):
        embed_cached(HashEmbedder(dim=32), texts, tmp_path, "t", log=quiet, verify=300)


def test_extraction_skips_failures_and_recovers_from_torn_line(tmp_path):
    from chatscale.extract import MockClient, load_extractions, run_extraction
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data), n_questions=5, n_filler=60)
    pool = load_pool([data])
    keys = sorted(pool.sessions)[:40]
    ext = tmp_path / "ext"
    quiet = lambda m: None

    class Flaky(MockClient):
        n = 0
        def chat(self, messages, max_tokens):
            Flaky.n += 1
            if Flaky.n % 7 == 0:
                raise ConnectionError("boom")
            return super().chat(messages, max_tokens)

    failed = run_extraction(pool, keys, ext, Flaky(), log=quiet)
    assert failed > 0
    with (ext / "facts.jsonl").open("a") as f:           # simulate a write cut off mid-record
        f.write('{"session": "half')
    assert run_extraction(pool, keys, ext, MockClient(), log=quiet) == 0
    summaries, facts, meta = load_extractions(ext)
    assert set(keys) <= set(summaries) and set(keys) <= set(facts)
    assert meta["hardware"]["cpu_logical_cores"] >= 1


def test_real_client_against_openai_compatible_server(tmp_path, capsys):
    """Exercise ChatClient + extract CLI over HTTP, trial limit, size-ordered extraction and coverage report."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from chatscale.extract import MockClient, load_extractions

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body["model"], body["temperature"]))
            reply = MockClient().chat(body["messages"], body["max_tokens"])
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{srv.server_port}/v1"

    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    ext = tmp_path / "ext"
    base = ["--data", str(data), "--sizes", "200,1000", "--extractions", str(ext)]

    # trial run: only 40 sessions, and they are the smallest size's sessions first
    main(["extract", *base, "--endpoint", endpoint, "--model", "test-model", "--workers", "4", "--max-sessions", "40"])
    summaries, facts, meta = load_extractions(ext)
    assert len(summaries) == 40 and len(facts) == 40
    assert meta["model"] == "test-model"
    assert seen[0] == ("/v1/chat/completions", "test-model", 0)
    pool = load_pool([data])
    evidence = {k for q in pool.questions for k in q.evidence_keys}
    assert evidence & set(summaries)                      # evidence comes first

    capsys.readouterr()
    main(["info", *base])
    out = capsys.readouterr().out
    assert "sessions missing" in out

    # finish; smaller size becomes runnable before the larger one would be
    main(["extract", *base, "--endpoint", endpoint, "--model", "test-model", "--workers", "4"])
    capsys.readouterr()
    main(["info", *base])
    out = capsys.readouterr().out
    assert out.count("complete, ready to run") == 2
    srv.shutdown()


def test_import_longmemeval_release(tmp_path):
    """The authors' released expansions (their file format) replace LLM extraction."""
    import zipfile
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    pool = load_pool([data])

    summ, turn_facts = {}, {}
    for key, s in pool.sessions.items():
        rid = key.replace("answer_", "")                      # the release strips this prefix
        summ[rid] = " ".join(t.content for t in s.turns if t.role == "user")[:300]
        for i, t in enumerate(s.turns):
            if t.role == "user":
                turn_facts[f"{rid}_{i + 1}"] = [t.content] if "answer" in key else []
    skipped = sorted(summ)[0]
    del summ[skipped]                                          # one session the release lacks
    turn_facts[next(iter(turn_facts))] = None                  # failed expansions are None in the release

    z = tmp_path / "release.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("index_expansion_logs/data_5_filler_sess.json.session-summ.json", json.dumps(summ))
        f.writestr("index_expansion_logs/data_6.json.turn-userfact.fewshot.json", json.dumps(turn_facts))
        f.writestr("index_expansion_logs/data_6.json.turn-keyphrase.json", json.dumps({"x": "ignored"}))

    ext = tmp_path / "ext"
    main(["import-expansions", str(z), "--data", str(data), "--extractions", str(ext)])
    from chatscale.extract import load_extractions
    summaries, facts, meta = load_extractions(ext)
    assert len(summaries) == len(pool.sessions) and meta["facts_variant"] == "user-turn"
    assert meta["coverage"]["with_summary"] == len(pool.sessions) - 1
    ev = pool.questions[0].evidence_keys[0]
    assert {"turn": 2, "speaker": "user"}.items() <= facts[ev]["facts"][-1].items()

    out = tmp_path / "results"
    main(["run", "--data", str(data), "--sizes", "200,1000", "--extractions", str(ext), "--embedder", "hash",
          "--out", str(out), "--cache", str(tmp_path / "cache")])
    rows = list(csv.DictReader((next(out.iterdir()) / "summary.csv").open()))
    facts_row = next(r for r in rows if r["format"] == "facts" and r["size"] == "1000")
    assert float(facts_row["turn_any@5"]) > 0.5

    # a release that does not match the dataset is refused
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "x.session-summ.json").write_text(json.dumps({"nope": "summary"}))
    import pytest
    with pytest.raises(SystemExit):
        main(["import-expansions", str(bad), "--data", str(data), "--extractions", str(tmp_path / "ext2")])
    assert not (tmp_path / "ext2").exists()


def test_import_accepts_tar_archives(tmp_path):
    import tarfile
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    pool = load_pool([data])
    summ = {k.replace("answer_", ""): "a summary" for k in pool.sessions}
    src = tmp_path / "x.session-summ.json"
    src.write_text(json.dumps(summ))
    tgz = tmp_path / "release.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(src, arcname="logs/x.session-summ.json")
    ext = tmp_path / "ext"
    # summaries only: fact coverage is 0%, so the import must refuse without --force ...
    import pytest
    with pytest.raises(SystemExit):
        main(["import-expansions", str(tgz), "--data", str(data), "--extractions", str(ext)])
    # ... and accept it with --force
    main(["import-expansions", str(tgz), "--data", str(data), "--extractions", str(ext), "--force"])
    from chatscale.extract import load_extractions
    summaries, _, _ = load_extractions(ext)
    assert all(r["summary"] == "a summary" for r in summaries.values())


def test_import_handles_lists_stored_as_strings(tmp_path):
    from chatscale.importer import _as_list
    assert _as_list('["The user has a cat.", "The user lives in Denver."]') == ["The user has a cat.", "The user lives in Denver."]
    assert _as_list("[not json") == ["[not json"]
    assert _as_list("  ") == [] and _as_list(None) == [] and _as_list(["a fact", ""]) == ["a fact"]


def test_questions_with_uncovered_evidence_are_left_out(tmp_path):
    """Every format is scored on the same questions; a missing summary for an evidence session drops that question."""
    import zipfile
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    pool = load_pool([data])
    summ, turn_facts = {}, {}
    for key, s in pool.sessions.items():
        rid = key.replace("answer_", "")
        summ[rid] = "summary of " + key
        for i, t in enumerate(s.turns):
            if t.role == "user":
                turn_facts[f"{rid}_{i + 1}"] = [t.content]
    dropped_q = pool.questions[0]
    for k in dropped_q.evidence_keys:
        del summ[k.replace("answer_", "")]
    z = tmp_path / "release.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.session-summ.json", json.dumps(summ))
        f.writestr("a.turn-userfact.json", json.dumps(turn_facts))
    ext = tmp_path / "ext"
    main(["import-expansions", str(z), "--data", str(data), "--extractions", str(ext)])
    out = tmp_path / "results"
    main(["run", "--data", str(data), "--sizes", "200", "--extractions", str(ext), "--embedder", "hash",
          "--out", str(out), "--cache", str(tmp_path / "cache")])
    run_dir = next(out.iterdir())
    meta = json.loads((run_dir / "run_meta.json").read_text())
    assert meta["question_coverage"]["dropped_for_missing_evidence"] == 1
    assert meta["n_questions"] == len(pool.questions) - 1
    qids = {json.loads(l)["qid"] for l in (run_dir / "per_question.jsonl").open()}
    assert dropped_q.qid not in qids
    assert "left out" in (run_dir / "report.md").read_text()
    out2 = tmp_path / "results2"
    main(["run", "--data", str(data), "--sizes", "200", "--extractions", str(ext), "--embedder", "hash",
          "--out", str(out2), "--cache", str(tmp_path / "cache"), "--all-questions"])
    meta2 = json.loads((next(out2.iterdir()) / "run_meta.json").read_text())
    assert meta2["n_questions"] == len(pool.questions)


def test_spark_stage_end_to_end(tmp_path):
    """PySpark: load/clean/join/explore the data, then aggregate a run's results."""
    import pytest
    pytest.importorskip("pyspark")
    import zipfile
    from chatscale.spark_eda import analyze_results, prepare_and_explore
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    pool = load_pool([data])
    summ = {k.replace("answer_", ""): "summary" for k in pool.sessions}
    del summ[pool.questions[0].evidence_keys[0].replace("answer_", "")]
    tf = {f"{k.replace('answer_', '')}_{i + 1}": [t.content] for k, s in pool.sessions.items()
          for i, t in enumerate(s.turns) if t.role == "user"}
    z = tmp_path / "r.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("x.session-summ.json", json.dumps(summ))
        f.writestr("x.turn-userfact.json", json.dumps(tf))
    ext = tmp_path / "ext"
    main(["import-expansions", str(z), "--data", str(data), "--extractions", str(ext)])
    quiet = lambda m: None
    ov = prepare_and_explore(str(data), str(tmp_path / "eda"), str(ext), log=quiet)
    assert ov["questions"] == 30 and ov["answerable_questions"] == 29
    assert ov["distinct_session_ids"] == len(pool.sessions)
    assert ov["questions_fully_covered"] == 28 and ov["empty_messages"] == 0
    for name in ("message_lengths.png", "question_types.png", "coverage_by_question_type.png",
                 "coverage.csv", "messages.parquet", "sessions.parquet"):
        assert (tmp_path / "eda" / name).exists(), name
    out = tmp_path / "results"
    main(["run", "--data", str(data), "--sizes", "200,1000", "--extractions", str(ext), "--embedder", "hash",
          "--out", str(out), "--cache", str(tmp_path / "cache")])
    sp = analyze_results(str(next(out.iterdir())), log=quiet)
    rows = list(csv.DictReader((sp / "recall_by_size_format.csv").open()))
    assert len(rows) == 8 and (sp / "recall_by_size.png").exists()


def test_strategies_and_diagnosis(tmp_path, capsys):
    """flat must reproduce the raw format; every strategy, level-1 rate and diagnosis field is written."""
    import numpy as np
    from chatscale.strategies import _mcnemar_p, _votes
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    sizes, ext, cache = "200,1000,5000", tmp_path / "ext", tmp_path / "cache"
    main(["extract", "--data", str(data), "--sizes", sizes, "--endpoint", "mock", "--extractions", str(ext)])
    main(["run", "--data", str(data), "--sizes", sizes, "--extractions", str(ext), "--embedder", "hash",
          "--out", str(tmp_path / "res"), "--cache", str(cache), "--no-report"])
    main(["strategies", "--data", str(data), "--sizes", sizes, "--extractions", str(ext), "--embedder", "hash",
          "--out", str(tmp_path / "strat"), "--cache", str(cache), "--keep", "10",
          "--check-run", str(next((tmp_path / "res").iterdir()))])
    run_dir = next((tmp_path / "res").iterdir())
    st_dir = next((tmp_path / "strat").iterdir())
    raw = {r["size"]: float(r["sess_any@5"]) for r in csv.DictReader((run_dir / "summary.csv").open())
           if r["format"] == "raw"}
    rows = list(csv.DictReader((st_dir / "strategies.csv").open()))
    assert {r["strategy"] for r in rows} == {"flat", "user-only", "vote", "summary>raw", "vote>raw", "summary>user"}
    for r in rows:
        if r["strategy"] == "flat":
            assert abs(float(r["sess@5"]) - raw[r["size"]]) < 1e-3
    two_level = [r for r in rows if r["strategy"] == "summary>raw" and r["size"] == "5000"][0]
    flat = [r for r in rows if r["strategy"] == "flat" and r["size"] == "5000"][0]
    assert int(two_level["mean_compared"]) < int(flat["mean_compared"])     # searched fewer records
    diag = [json.loads(l) for l in (st_dir / "diagnosis.jsonl").open()]
    assert all(d["session_rank"] >= 1 for d in diag)
    assert all(d["session_rank"] <= 5 for d in diag if d["hit"])      # (ties can rank <=5 yet miss)
    assert any("filler_as_close_share" in d for d in diag)
    assert (st_dir / "strategies.png").exists() and (st_dir / "level1_recall.csv").exists()
    out = capsys.readouterr().out
    assert "Why flat search missed" in out and "consistency check passed" in out and "cache check passed" in out

    c, v, best = _votes(np.array([2, 1, 2, 1, 2, 3]), np.array([.9, .5, .1, .4, .2, .95]), 2)
    assert c.tolist() == [1, 2, 3] and np.allclose(v, [.45, .55, .95]) and best.tolist() == [1, 0, 5]
    assert _mcnemar_p(10, 2) == 0.0386 and _mcnemar_p(0, 0) is None


def test_rerank_strategies(tmp_path, monkeypatch):
    """Re-ranking strategies run end to end, never beat their ceiling, and the cross-encoder wrapper keeps order."""
    import types
    import numpy as np
    from chatscale.strategies import CrossEncoderReranker, _best_per_group
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    out = tmp_path / "strat"
    main(["strategies", "--data", str(data), "--sizes", "200,1000,5000", "--embedder", "hash",
          "--extractions", str(tmp_path / "none"), "--out", str(out), "--cache", str(tmp_path / "cache"),
          "--reranker", "lexical", "--strategies", "flat,rerank30,rerank100,vote>rerank,rerank100+ctx", "--keep", "10"])
    d = next(out.iterdir())
    rows = list(csv.DictReader((d / "strategies.csv").open()))
    assert {r["strategy"] for r in rows} == {"flat", "rerank30", "rerank100", "vote>rerank", "rerank100+ctx"}
    assert (d / "rescue_by_flat_rank.csv").exists()
    from chatscale.data import load_pool
    from chatscale.formats import build_raw
    from chatscale.strategies import _rerank_text
    pool = load_pool([data])
    key = pool.questions[0].evidence_keys[0]
    raw = build_raw(pool, [key], "all")
    g = int(np.flatnonzero(raw.turn == 2)[0])
    assert _rerank_text(pool, raw, g, True, 2000) == (
        "assistant: Happy to help.\nuser: " + pool.sessions[key].turns[2].content)
    diag = [json.loads(l) for l in (d / "diagnosis.jsonl").open()]
    for r in rows:
        if r["strategy"] in ("rerank100", "rerank100+ctx"):
            ceiling = np.mean([d_["session_rank"] <= 100 for d_ in diag if d_["size"] == int(r["size"])])
            assert float(r["sess@5"]) <= ceiling + 1e-9

    # best-per-group keeps the m best messages of each conversation
    codes = np.array([1, 1, 1, 2, 2, 3])
    scores = np.array([.1, .9, .5, .3, .8, .2])
    assert sorted(_best_per_group(np.arange(6), codes, scores, 2).tolist()) == [1, 2, 3, 4, 5]

    # the cross-encoder wrapper returns scores in the caller's order despite length-sorting
    class FakeCE:
        def __init__(self, model, max_length=None):
            self.model = types.SimpleNamespace(half=lambda: None)
        def predict(self, pairs, batch_size=None, show_progress_bar=None):
            return np.array([float(len(t)) for _, t in pairs])
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=FakeCE))
    texts = ["aa", "a", "aaaa", "aaa"]
    assert CrossEncoderReranker("fake").score("q", texts).tolist() == [2.0, 1.0, 4.0, 3.0]


def test_why_diagnostics_and_judge(tmp_path, capsys):
    """`why` writes the score gap, hubs, misses and sample, and scores an LLM judge's picks."""
    import re as _re
    from chatscale.data import load_pool
    from chatscale.embed import HashEmbedder
    from chatscale.why import run_why
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    pool = load_pool([data])

    class Judge:
        """Picks every candidate that states one of the fixture's personal facts."""
        model = "fake-judge"
        def chat(self, messages, max_tokens):
            text = messages[0]["content"]
            nums = [n for n, body in _re.findall(r"^\[(\d+)\] \([^)]*\) \w+: (.*)$", text, flags=_re.M)
                    if _re.search(r"adopted a cat|My sister|started learning|training for a marathon|favorite tea", body)]
            return ", ".join(nums[:5]) or "none"

    out = run_why(pool, [200, 1000, 5000], HashEmbedder(), None, tmp_path / "w", tmp_path / "cache",
                  judge=Judge(), judge_limit=50, log=print)
    meta = json.loads((out / "why_meta.json").read_text())
    s = meta["summary"]
    assert s["score_gap"]["right_score_constant"] is True
    assert len(s["score_gap"]["by_size"]) == 3
    assert s["hubs"]["slots"] == 29 * 5
    assert 0 <= s["judge"]["judge_hit"] <= 1 and s["judge"]["n"] > 0
    assert s["judge"]["judge_hit"] >= s["judge"]["flat_hit_same_questions"]      # this judge knows the topics
    assert (out / "misses_sample.md").exists() and (out / "score_gap.png").exists() and (out / "hubs.csv").exists()
    assert "A stronger judge" in capsys.readouterr().out


def test_generic_filler_excludes_simulated_personal_sessions(tmp_path):
    from chatscale.archive import build_all
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    pool = load_pool([data])
    # add a "simulated personal" filler session with a hex-style id
    hexkey = "3f2a9c1d"
    pool.sessions[hexkey] = pool.sessions[pool.filler_keys[0]]
    pool.filler_keys = sorted(pool.filler_keys + [hexkey])
    assert hexkey in pool.filler_keys
    pool.restrict_filler("generic")
    assert hexkey not in pool.filler_keys and pool.filler_source == "generic"
    assert all(k.startswith(("sharegpt", "ultrachat")) for k in pool.filler_keys)
    hist = build_all(pool, pool.questions, [1000], 0, "shared")
    assert all(hexkey not in h[1000] for h in hist.values())
    assert all(set(q.evidence_keys) <= set(hist[q.qid][1000]) for q in pool.questions)


def test_updates_scores_the_current_version(tmp_path, capsys):
    """Knowledge-update questions get an old and a new session; supersede should prefer the new one."""
    import numpy as np
    from chatscale.updates import supersede, current_session
    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    entries = json.loads(data.read_text())
    for e in entries:
        if e["question_type"] != "knowledge-update" or e["question_id"].endswith("_abs"):
            continue
        new_sid = e["answer_session_ids"][0]
        i = e["haystack_session_ids"].index(new_sid)
        new_turns = e["haystack_sessions"][i]
        fact = next(t for t in new_turns if t.get("has_answer"))
        old_value = "Pepper" if e["answer"] != "Pepper" else "Biscuit"
        old_turns = [dict(t) for t in new_turns]
        for t in old_turns:
            if t.get("has_answer"):
                t["content"] = t["content"].replace(e["answer"], old_value)
        old_sid = new_sid.replace("_1", "_0")
        e["haystack_session_ids"].append(old_sid)
        e["haystack_dates"].append("2023/01/02 (Mon) 09:00")       # older than every other session
        e["haystack_sessions"].append(old_turns)
        e["haystack_dates"][i] = "2023/05/30 (Tue) 09:00"          # the update is the newest
        e["answer_session_ids"].append(old_sid)
    data.write_text(json.dumps(entries))

    pool = load_pool([data])
    ku = [q for q in pool.questions if q.qtype == "knowledge-update"]
    assert ku and all(len(q.evidence_keys) == 2 for q in ku)
    key, how = current_session(pool, ku[0])
    assert how == "answer text" and pool.sessions[key].date.startswith("2023/05/30")

    main(["updates", "--data", str(data), "--sizes", "200,1000", "--embedder", "hash",
          "--out", str(tmp_path / "u"), "--cache", str(tmp_path / "cache"), "--tau", "0.5"])
    out = capsys.readouterr().out
    assert "is the CURRENT version in the top 5" in out and "does superseding hurt them" in out
    d = next((tmp_path / "u").iterdir())
    rows = [json.loads(l) for l in (d / "updates.jsonl").open()]
    assert all("found_current" in r for r in rows if r["qtype"] == "knowledge-update")

    # unit check: an older near-duplicate drops below its newer version
    vecs = np.array([[1.0, 0.0], [0.99, 0.141], [0.0, 1.0]])
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    scores = np.array([0.9, 0.8, 0.85])
    when = np.array([1.0, 2.0, 3.0])                                # message 0 is oldest
    top = supersede(np.arange(3), scores, vecs, when, np.array([0, 1, 2]), 0.9, 3)
    assert top.tolist() == [2, 1, 0]


def test_slow_learner(tmp_path, capsys):
    """Untrained learner = flat search; gradients are exact; a run writes every table and flat is reproduced."""
    import numpy as np
    from chatscale.learner import Adapter, VARIANTS, _step_grads, make_pairs
    rng = np.random.default_rng(0)
    A, P = rng.normal(size=(6, 8)), rng.normal(size=(6, 8))
    ad = Adapter(8)
    assert np.allclose(ad.q(A) @ ad.m(P).T, A @ P.T)                      # starts as plain search
    ad.Wq, ad.Wm = rng.normal(size=(8, 8)) * .1, rng.normal(size=(8, 8)) * .1
    groups = np.array([0, 0, 1, 2, 2, 3])
    _, gq, _ = _step_grads(ad, A, P, .5, groups)
    o = ad.Wq[2, 3]
    ad.Wq[2, 3] = o + 1e-6; lp = _step_grads(ad, A, P, .5, groups)[0]
    ad.Wq[2, 3] = o - 1e-6; lm = _step_grads(ad, A, P, .5, groups)[0]
    ad.Wq[2, 3] = o
    assert abs((lp - lm) / 2e-6 - gq[2, 3]) < 1e-6

    data = tmp_path / "fixture.json"
    make_fixture.main(str(data))
    sizes, cache = "200,1000", tmp_path / "cache"
    main(["run", "--data", str(data), "--sizes", sizes, "--embedder", "hash", "--formats", "raw",
          "--out", str(tmp_path / "res"), "--cache", str(cache), "--no-report"])
    main(["learn", "--data", str(data), "--sizes", sizes, "--embedder", "hash", "--out", str(tmp_path / "learn"),
          "--cache", str(cache), "--variants", "learner,shuffled-pairs,no-replay", "--lrs", "1e-3"])
    out = next((tmp_path / "learn").iterdir())
    for f in ("summary.csv", "by_type.csv", "forgetting.csv", "training.csv", "per_question.jsonl",
              "learn_meta.json", "adapter-1000-learner.npz"):
        assert (out / f).exists(), f
    run_dir = next((tmp_path / "res").iterdir())
    raw = {(r["size"]): float(r["sess_any@5"]) for r in csv.DictReader((run_dir / "summary.csv").open())}
    learn = list(csv.DictReader((out / "summary.csv").open()))
    rows = [json.loads(l) for l in (out / "per_question.jsonl").open()]
    assert not any(r["qtype"] == "knowledge-update" for r in rows)        # the 398-question set by default
    ku_free = [r for r in rows]
    for r in learn:
        if r["variant"] == "flat" and r["metric"] == "sess@5":
            # flat here = run's raw on the same (non-knowledge-update) questions
            run_rows = [json.loads(l) for l in (run_dir / "per_question.jsonl").open()]
            same = [x["sess_any@5"] for x in run_rows if x["size"] == int(r["size"]) and x["qtype"] != "knowledge-update"]
            assert abs(float(r["value"]) - sum(same) / len(same)) < 1e-3
    assert "Session / turn recall@5" in capsys.readouterr().out
