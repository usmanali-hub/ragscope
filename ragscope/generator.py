"""Seeded synthetic RAG logs with a planted regression in window 2.

Synthetic and self-authored: queries are templates, relevance is planted,
and window 2 is deliberately worse (relevant docs pushed out of the top
ranks, higher latency, lower and shifted scores, fewer citations, more
abstentions) so the alerting path can be tested against a known truth.
Real logs will be messier; the generator proves detection wiring, not
detection rates in production.
"""
from __future__ import annotations

import random

from .logs import LogRecord

TOPICS = ["billing", "shipping", "refunds", "accounts", "security",
          "integrations", "reports", "mobile", "api", "pricing"]


def _record(rng: random.Random, i: int, degraded: bool) -> LogRecord:
    topic = TOPICS[i % len(TOPICS)]
    relevant = (f"{topic}-doc-{i % 7}", f"{topic}-doc-{(i + 3) % 7}")
    pool = [f"{t}-doc-{j}" for t in TOPICS for j in range(7)
            if f"{t}-doc-{j}" not in relevant]
    distractors = rng.sample(pool, 8)
    if degraded:
        # Relevant docs usually buried below rank 5 or missing entirely.
        retrieved = distractors[:]
        for doc in relevant:
            if rng.random() < 0.45:
                retrieved.insert(rng.randint(4, 8), doc)
        retrieved = retrieved[:8]
        scores = tuple(round(rng.uniform(0.25, 0.62), 3) for _ in retrieved)
        latency = rng.uniform(650, 1600)
        abstained = rng.random() < 0.22
        cited = (not abstained) and rng.random() < 0.55
        feedback = rng.choice([1, -1, -1, None])
    else:
        retrieved = [relevant[0], distractors[0], relevant[1]] + distractors[1:5]
        if rng.random() < 0.15:  # occasional imperfect ranking
            retrieved[0], retrieved[1] = retrieved[1], retrieved[0]
        retrieved = retrieved[:8]
        scores = tuple(round(0.95 - 0.06 * rank + rng.uniform(-0.02, 0.02), 3)
                       for rank in range(len(retrieved)))
        latency = rng.uniform(180, 520)
        abstained = rng.random() < 0.04
        cited = (not abstained) and rng.random() < 0.93
        feedback = rng.choice([1, 1, 1, -1, None])
    scores = tuple(sorted(scores, reverse=True))
    citations = tuple(d for d in retrieved[:2]) if cited else ()
    return LogRecord(
        query=f"how does {topic} work case {i}",
        retrieved_ids=tuple(retrieved), scores=scores,
        relevant_ids=relevant,
        answer="" if abstained else f"Answer about {topic}.",
        citations=citations, latency_ms=round(latency, 1),
        feedback=feedback, abstained=abstained,
        ts=f"2026-12-{'01' if not degraded else '08'}T00:{i % 60:02d}:00",
    )


def generate(seed: int = 7, per_window: int = 200
             ) -> tuple[list[LogRecord], list[LogRecord]]:
    """(healthy window, regressed window), deterministic for a seed."""
    rng = random.Random(seed)
    before = [_record(rng, i, degraded=False) for i in range(per_window)]
    after = [_record(rng, i, degraded=True) for i in range(per_window)]
    return before, after
