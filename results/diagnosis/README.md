# Why links are missed (diagnosis, 2026-12-10)

45 (seed, target) pairs from the 121 multi-session questions: 15 found by the classifier (top 5), 15 missed inside
the top 50 candidates, 15 missed outside. Judged without seeing the group: A same topic, B shared specific
detail, C linked only by the question. `sample_pairs.csv` = pairs as judged, `judgements_clean.csv` = judgements,
`SEALED_groups.csv` = groups (opened after judging).

Result: 42 A, 3 B, 0 C. Misses are not unreachable links: the competition is other simulated people's
conversations on the same topics and near-copies of the same storyline. With only the question's own
conversations plus generic chats as the archive, Link R@5 rises to 0.72 (centroid) / 0.81 (shared words),
from 0.24 / 0.35.
