"""Generate a small synthetic file in LongMemEval's exact JSON format.

Used to test the pipeline without downloading the real dataset. The content is
nonsense-ish but structurally faithful: per-question haystacks, answer_session_ids,
has_answer turn labels, abstention questions, and session ids shared across
questions as filler.
"""
import json
import random
import sys

TOPICS = ["gardening", "python", "travel", "cooking", "chess", "music", "running", "finance",
          "photography", "astronomy", "knitting", "cycling", "history", "movies", "baking"]
FACTS = [
    ("I adopted a cat named {x} last spring.", "What is the name of my cat?", "{x}"),
    ("My sister {x} just moved to Denver.", "Which sister of mine moved to Denver?", "{x}"),
    ("I started learning the {x} this year.", "Which instrument did I start learning?", "{x}"),
    ("I am training for a marathon in {x}.", "Where is the marathon I am training for?", "{x}"),
    ("My favorite tea is {x}.", "What is my favorite tea?", "{x}"),
]
FILL = ["Mira", "Osaka", "cello", "oolong", "Biscuit", "Lena", "Lisbon", "banjo", "rooibos", "Pepper"]


def filler_session(rng, sid):
    topic = rng.choice(TOPICS)
    turns = []
    for _ in range(rng.randint(3, 7)):
        turns.append({"role": "user", "content": f"Can you explain something about {topic}? {rng.randint(0, 9999)}"})
        turns.append({"role": "assistant", "content": f"Sure, here is some general information about {topic}. " * rng.randint(1, 4)})
    return sid, turns


def main(out_path, n_questions=30, n_filler=2000, seed=0):
    rng = random.Random(seed)
    pool = [filler_session(rng, f"sharegpt_{i}") for i in range(n_filler)]
    entries = []
    qtypes = ["single-session-user", "single-session-assistant", "multi-session",
              "temporal-reasoning", "knowledge-update", "single-session-preference"]
    for qi in range(n_questions):
        tmpl, q, a = FACTS[qi % len(FACTS)]
        x = rng.choice(FILL)
        qid = f"q{qi:04d}" + ("_abs" if qi == n_questions - 1 else "")
        ans_sid = f"answer_{qi:04d}_1"
        ev_turns = [
            {"role": "user", "content": f"Quick question about {rng.choice(TOPICS)}."},
            {"role": "assistant", "content": "Happy to help."},
            {"role": "user", "content": tmpl.format(x=x), "has_answer": True},
            {"role": "assistant", "content": "That sounds lovely!", "has_answer": False},
        ]
        hay = rng.sample(pool, 39) + [(ans_sid, ev_turns)]
        rng.shuffle(hay)
        entries.append({
            "question_id": qid, "question_type": qtypes[qi % len(qtypes)],
            "question": q, "answer": a.format(x=x), "question_date": "2023/06/01 (Thu) 10:00",
            "haystack_session_ids": [s for s, _ in hay],
            "haystack_dates": [f"2023/05/{rng.randint(1, 28):02d} (Mon) 09:00" for _ in hay],
            "haystack_sessions": [t for _, t in hay],
            "answer_session_ids": [ans_sid],
        })
    with open(out_path, "w") as f:
        json.dump(entries, f)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fixture.json")
