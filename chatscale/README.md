# chatscale

How do retrieval accuracy and computing cost change as a chat archive grows from
1K to 100K messages, and does compressing the archive (summaries, extracted
facts) pay off? chatscale is a benchmark anyone can run on an ordinary computer:
CPU only, no GPU, plain `pip install`.

It extends the memory-format comparison in Section 5.2 of the LongMemEval paper
(Wu et al., ICLR 2025). That comparison used two history sizes. This one uses a
scaling sweep, small local models, and measures local computing cost alongside
accuracy.

## What it compares

| Format  | One record per… | What a hit points to |
|---------|-----------------|----------------------|
| `raw`     | message | the exact message |
| `summary` | session (LLM-written summary) | the session only |
| `facts`   | extracted fact (with speaker and source message) | the cited message |
| `hybrid`  | message, plus facts as extra search keys | the original message (LongMemEval's "fact-augmented keys") |

Every format uses the same embedding model, the same brute-force cosine search,
the same questions and the same top-k.

## What it measures

| Metric | Meaning | Depends on the machine? |
|---|---|---|
| Session Recall@k | Did the top k include a record from an evidence session? (`any` and `all` variants) | no |
| Turn Recall@k | Did the top k point to an exact evidence message? This is the attribution metric. It doesn't exist for summaries. | no |
| Index size | Vectors plus record text for one history | no |
| Search latency | Cosine top-k over one history | **yes** |
| Embedding time | Time to embed one history on this machine | **yes** |
| Extraction time | LLM time to summarize and extract one history | **yes** (the bundle maker's machine) |
| Peak RAM | Peak memory of the whole run | **yes** |

Every run writes `run_meta.json` with the CPU, RAM, OS and model versions, so
the machine-dependent numbers can be compared fairly.

## Quick start

```bash
pip install -e .                                    # Python 3.10+

# 1. Get the data (Hugging Face: xiaowu0162/longmemeval-cleaned)
#    longmemeval_s_cleaned.json, plus longmemeval_m_cleaned.json for large sizes

# 2. Check that the data can reach the sizes you want
chatscale info --data longmemeval_s_cleaned.json longmemeval_m_cleaned.json

# 3. Get the precomputed summaries and facts (no LLM needed)
chatscale fetch <bundle URL or path> --sha256 <checksum>

# 4. Run it
chatscale run --data longmemeval_s_cleaned.json longmemeval_m_cleaned.json
```

Results go to `results/run-<timestamp>/`:
- `summary.csv`: one row per size and format
- `by_question_type.csv`
- `per_question.jsonl`: every question's top-k records
- `report.md` and `scaling.png`

The first run embeds every message it needs, which is the slow part on a CPU.
Progress is saved as it goes: you can stop with Ctrl-C and rerun the same command
to continue, and later runs reuse everything already embedded.

Useful flags:
- `--sizes 1k --limit 50`: quick trial run (about 1,500 messages to embed)
- `--formats raw`: needs no bundle
- `--roles user`: index only user messages, as the paper did
- `--embedder hash`: no model download
- `--embedder st --embed-model dunzhang/stella_en_1.5B_v5`: match the paper's retriever (needs a GPU, `pip install -e .[gpu]`)
- `--onnx-provider dml` (any Windows GPU, after `pip install onnxruntime-directml`) or
  `--onnx-provider cuda` (NVIDIA, after `pip install fastembed-gpu`): embed on a GPU
- `--max-chars 1000`: clip records harder before embedding, for speed (default 2000,
  about the model's 512-token limit)
- `--filler per-question`: give every question its own filler sessions (see below)
- `--filler-source generic`: use only ShareGPT/UltraChat sessions as filler, so a history contains no other
  simulated person's personal chats (LongMemEval's personal sessions come from many different simulated users)

## Search strategies, and why flat search misses

```bash
chatscale strategies --data longmemeval_s_cleaned.json --extractions extractions
```

Uses the same questions, histories and embedding cache as `run`, so after a run only
the questions are embedded again. Every strategy returns 5 original messages and is
scored the same way as the `raw` format:

| Strategy | How the 5 messages are chosen |
|---|---|
| `flat` | every message ranked by similarity (identical to `raw`; the baseline) |
| `user-only` | only user messages are searched |
| `vote` | conversations ranked by the mean of their 3 best message scores; best message of each of the top 5 |
| `summary>raw` | summaries pick `--keep` conversations (default 30), then the 5 best messages inside them |
| `vote>raw` | votes pick `--keep` conversations, then the 5 best messages inside them |
| `summary>user` | as `summary>raw`, searching only user messages inside them |
| `rerank30`, `rerank100` | the 30 or 100 most similar messages re-scored by `--reranker`; best 5 returned |
| `vote>rerank` | votes pick `--keep` conversations; their 3 best messages each are re-scored |
| `rerank30+ctx`, `rerank100+ctx` | as `rerank30`/`rerank100`, but the re-ranker also reads the message just before each candidate |

`--reranker BAAI/bge-reranker-base` (a cross-encoder; GPU recommended), `cross-encoder/ms-marco-MiniLM-L-6-v2`
(small enough for a CPU), or `lexical` (word overlap, no model). The re-ranking results are printed next to
the best a perfect re-ranker could do with the same candidates.

Pass `--check-run results/run-<timestamp>` to confirm that `flat` gives exactly the `raw`
numbers of that run. It prints, and writes to `results/strategies-<timestamp>/`:
- `strategies.csv`: accuracy, records compared and search time per size and strategy, plus how many
  questions each strategy gains and loses against `flat`, with an exact McNemar test
- `level1_recall.csv`: how often the first level keeps the right conversation, for 5 to 100 kept
- `diagnosis.jsonl`: for flat search, where the right message ranked, what filled the top 5
  (assistant replies, message length), word overlap between question and answer, and a date check
  (whether evidence sessions are dated closer to the question than filler, which would make a date
  filter unfair)
- `strategies.png`, `miss_ranks.png`

## Why does search miss?

```bash
chatscale why --data longmemeval_s_cleaned.json --extractions extractions [--judge-model qwen2.5:7b]
```

Checks, not methods: (1) the score gap between the right message and the top-5 cutoff at each size, and how
fast the number of messages scoring above the right one grows; (2) hubs, messages that fill the top 5 for many
questions; (3) what wins: similarity of the winners to the right message, their speaker and source, and whether
a winner already contains the expected answer; (4) `misses_sample.md`, misses printed in full for reading.
With `--judge-model`, an LLM (any OpenAI-compatible endpoint, default Ollama) picks 5 of the 30 most similar
messages for a random sample of questions whose right conversation is among them.

## Facts that changed

```bash
chatscale updates --data longmemeval_s_cleaned.json --filler-source generic --sizes 1k,10k,50k
```

For LongMemEval's knowledge-update questions, scores whether the session with the *current* fact is in the
top 5 ("found current") and how often only the outdated session is ("stale only"), which the main score
cannot tell apart. Compares plain search with `supersede`: among the 30 most similar messages, an older
message is moved below a newer one from another conversation when the two are very similar (`--tau`, default
0.8). Uses only message dates. Reports the effect on the other question types too.

## PySpark stage

`pip install -e .[spark]` (needs Java 17+), then:

```bash
chatscale spark-eda --data longmemeval_s_cleaned.json --extractions extractions --out eda
chatscale spark-results results/run-<timestamp>
```

`spark-eda` reads the dataset with Spark, flattens it into question, session and
message tables, cleans it (parses dates, trims text, flags empty messages, finds
session ids reused with different content), left-joins the published summaries and
facts to measure coverage, writes the cleaned tables as Parquet, and saves tables
and charts. `spark-results` aggregates a run's per-question results by history
size, storage format and question type. `colab_spark.ipynb` runs both on Colab
(CPU runtime is enough).

## Running on a free Colab GPU

`colab_run.ipynb` does the whole run on Google Colab: downloads the dataset and the
published summaries and facts, imports them, embeds on the GPU, runs all four formats
at all four sizes, and saves everything to Google Drive (rerunning resumes).

## Fastest route: import the LongMemEval authors' summaries and facts

The LongMemEval authors released the session summaries and user facts their paper
used (written by Llama 3.1 8B). Importing them needs no LLM and takes a minute.

1. Download the "key expansion outputs" linked in the LongMemEval README, under
   *Index Expansion*: https://github.com/xiaowu0162/LongMemEval
2. Import the downloaded zip (or the folder it unpacks to):

```bash
chatscale import-expansions longmemeval_expansions.zip --data longmemeval_s_cleaned.json
chatscale run --data longmemeval_s_cleaned.json
```

The import prints how much of your dataset file the release covers and refuses to
write anything below 90%. Facts are about the user only and point to the user
message they came from. Extraction time is unknown for imported data, so
`extract s` reads 0; time a small sample with `chatscale extract --max-sessions`
if you need that cost.

## Making your own extraction bundle (slow)

Someone runs this once and publishes the result, e.g. as a GitHub release asset.

```bash
ollama pull llama3.2:3b
chatscale extract --data longmemeval_s_cleaned.json longmemeval_m_cleaned.json \
    --model llama3.2:3b            # resumable; Ctrl-C and rerun any time
chatscale pack --out chatscale-extractions.tar.gz   # prints the sha256 to publish
```

No GPU? Use `colab_extract.ipynb`: it runs this step on a free Google Colab GPU,
saves progress to Google Drive, and gives you the bundle to download. On a
CPU-only laptop this step can take a week or more.

Extraction goes smallest size first, so a run that stops early still leaves the
smaller sizes complete. `chatscale info` shows which sizes are ready, and
`--max-sessions 20` does a short trial.

`--endpoint` accepts any OpenAI-compatible server (Ollama, llama.cpp, LM Studio,
vLLM, hosted APIs). Extraction only covers the sessions the chosen
`--sizes`/`--seed`/`--filler` need. A bundle only fits runs that use the same
data, sizes, seed and filler mode. Different settings report the missing sessions and tell you to extract
them.

## How histories are built

- All sessions from the loaded files go into one pool. A question's evidence
  sessions are never used as filler for another question, since they describe a
  specific simulated user and would plant conflicting facts.
- Filler sessions are put in one fixed random order (set by `--seed`). A history
  of N messages is the question's evidence plus the shortest prefix of that order
  reaching N messages. That makes the sizes **nested**: the 1K history is inside
  the 10K one, and so on. Only the amount of filler changes between sizes.
- By default every question shares the same filler order (`--filler shared`), so
  a 100K run embeds and extracts about 100K messages plus the evidence. With
  `--filler per-question` each question gets its own order. That samples more
  varied filler, but together the histories cover nearly the whole pool, which
  roughly doubles preprocessing. To check that results don't depend on one
  filler sample, rerun with a different `--seed`.
- Each distinct record is embedded once and stored in `.cache/`, as self-contained
  chunk files that are either complete or absent (safe on Google Drive). Every run
  re-embeds a sample of cached texts first and stops if they no longer match.
  Each question searches only the records belonging to its own history.
- Abstention questions (`_abs`) are skipped, leaving 470 questions.

## Known limitations

- Long messages are clipped before extraction to fit small models' context
  windows (user 1,500 chars, assistant 600, session 12,000). The limits are set
  in `extract.py`.
- Index size and RAM come from flat float32 arrays. Real vector databases add
  overhead, and quantization would shrink them.
- With the small default embedder, absolute recall will be lower than the
  paper's Stella numbers. Compare trends, or use the Stella flag.
- `info` reports how many filler messages the pool really has. If
  LongMemEval_S alone can't reach 100K, add LongMemEval_M.

## Tests

```bash
pip install -e .[test] && pytest -q
```

The tests build a synthetic file in LongMemEval's format and run the whole
pipeline: mock extraction, pack, fetch, run and report.
