# Storage schema and design decisions

## Source data

LongMemEval cleaned release (<https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned>):

| file | size | questions | what a question holds |
|---|---:|---:|---|
| `longmemeval_s_cleaned.json` | 0.28 GB | 500 | ~40-50 chat sessions of history |
| `longmemeval_m_cleaned.json` | 2.74 GB | 500 | ~500 chat sessions of history |

Each file is one JSON array. Each question has its id, type, text, answer, date, the ids, dates and full turns of
the sessions in its history (`haystack_*`, aligned by position) and the ids of its evidence sessions.

## Two-step ingestion

1. **Landing (`pipeline/ingest/to_jsonl.py`)**: stream the array into JSON Lines, one question per line, with
   the standard library only. A single JSON array can only be read by Spark with `multiLine`, which parses the
   whole file in one task; JSON Lines is split across tasks. Memory stays at one question.
2. **Spark (`pipeline/ingest/ingest_spark.py`)**: read the landing files with an explicit schema (nothing
   inferred) and write four Parquet tables.

## Tables (`data/parquet/`)

| table | one row per | key | partitioned by | columns |
|---|---|---|---|---|
| `questions` | question | (source, question_id) | `source` | question_type, question, answer, question_time, is_abstention, n_sessions, n_evidence_sessions |
| `question_sessions` | session in a question's history | (source, question_id, pos) | `source` | session_key, is_evidence, date_str, session_time |
| `sessions` | distinct chat session | session_key | `kind` | session_id, session_time (earliest use), n_dates, n_messages, n_versions, n_question_uses, is_evidence |
| `messages` | message | (session_key, turn_idx) | `kind` | role, content, has_answer, n_chars, n_words |

## Decisions

- **Store each session once.** The same session appears in many questions' histories (S: 23,867 uses of 19,195
  sessions) and in both files. Storing it per use would multiply the message table many times over.
  `question_sessions` keeps the many-to-many link.
- **Key = id + content.** A session id reused with different content gets the key `<id>#<first 10 hex of the
  SHA-256 of its turns>`; otherwise the key is the id. A window over `session_id` counts distinct contents; a
  window over `session_key` picks one canonical copy (`row_number`, ordered by source, question, position) and
  counts how many questions use it.
- **Partition by what later jobs filter on.** Questions by `source` (S vs M). Sessions and messages by `kind`
  (`evidence`, `personal` = simulated personal chats, `sharegpt`, `ultrachat`), derived from the id prefix: the
  linking and ML jobs mostly read evidence + personal sessions, and the generic chats are the bulk.
- **Messages sorted by (session_key, turn_idx) within files**, so reading one session's messages touches few
  row groups.
- **Parquet**: columnar and compressed (S: 0.26 GB of JSON Lines → 0.10 GB of Parquet, almost all of it
  message text); jobs that only need counts or ids never read the text column.
- **A session's date belongs to its use, not to the session.** LongMemEval gives each question's history its
  own dates, so the same session can carry different dates in different questions (S: 3,942 of 19,195 sessions,
  up to 6 dates). The date is kept per use in `question_sessions`; `sessions.session_time` is the earliest use
  and `n_dates` counts the distinct dates. (A first version took the date of whichever copy came first, so
  adding M changed S sessions' dates; the earliest date does not depend on which files are loaded.)
- **Dates** are parsed from `2023/05/20 (Sat) 02:21` to timestamps; anything unparseable becomes null and is
  counted in the report instead of failing the job.
- **Text is kept as is** (no trimming or lowercasing) so it still matches the embedding cache, which is keyed by
  a hash of the exact text. Word counts use trimmed text.

## Checks (`ingest_report.json`)

Row counts per table, questions per source, sessions per kind, messages per role, ids with several contents,
unparsed dates, empty messages, total words, Parquet bytes and timings. For S alone it reproduces the earlier
EDA exactly: 500 questions, 23,867 question-session pairs, 19,195 sessions, 199,509 messages (99,053 user),
31.7M words, 10 empty messages, 0 conflicting ids, 0 unparsed dates; 3,942 sessions with more than one date. Loading S twice under two names keeps
19,195 sessions (stored once) and doubles `question_sessions`.
