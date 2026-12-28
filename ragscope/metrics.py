"""RAG quality metrics over a window of log records."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .logs import LogRecord


def recall_at_k(record: LogRecord, k: int) -> float | None:
    """Share of relevant docs in the top k; None without ground truth."""
    if not record.relevant_ids:
        return None
    found = set(record.retrieved_ids[:k]) & set(record.relevant_ids)
    return len(found) / len(set(record.relevant_ids))


def reciprocal_rank(record: LogRecord) -> float | None:
    if not record.relevant_ids:
        return None
    relevant = set(record.relevant_ids)
    for rank, doc_id in enumerate(record.retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile; pct in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def psi(expected: list[float], actual: list[float], bins: int = 10) -> float | None:
    """Population Stability Index between two score distributions.

    Bins are equal-width over the expected window's range; values outside
    fall into the edge bins. PSI < 0.1 is conventionally stable,
    0.1-0.25 moderate shift, > 0.25 large shift (a rule of thumb from
    credit scoring, labelled as such wherever it is reported).
    """
    if len(expected) < bins or not actual:
        return None
    lo, hi = min(expected), max(expected)
    if hi == lo:
        return 0.0
    width = (hi - lo) / bins

    def shares(values: list[float]) -> list[float]:
        counts = [0] * bins
        for v in values:
            idx = int((v - lo) / width)
            counts[max(0, min(bins - 1, idx))] += 1
        # Laplace smoothing so empty bins do not explode the log ratio.
        return [(c + 0.5) / (len(values) + 0.5 * bins) for c in counts]

    exp_shares, act_shares = shares(expected), shares(actual)
    return sum((a - e) * math.log(a / e)
               for e, a in zip(exp_shares, act_shares))


@dataclass(frozen=True)
class WindowMetrics:
    n: int
    recall_at_1: float | None
    recall_at_3: float | None
    recall_at_5: float | None
    mrr: float | None
    citation_coverage: float | None   # answered with >=1 citation
    citation_grounded: float | None   # citations that were retrieved
    abstention_rate: float
    latency_p50: float | None
    latency_p95: float | None
    latency_mean: float | None
    mean_top_score: float | None
    feedback_positive_rate: float | None
    labelled: int                     # records with ground truth


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def compute_metrics(records: list[LogRecord]) -> WindowMetrics:
    def collect(fn):
        return [v for r in records if (v := fn(r)) is not None]

    answered = [r for r in records if not r.abstained]
    cited = [r for r in answered if r.citations]
    grounded = [c for r in answered for c in r.citations
                if c in set(r.retrieved_ids)]
    all_citations = [c for r in answered for c in r.citations]
    latencies = [r.latency_ms for r in records if r.latency_ms is not None]
    feedback = [r.feedback for r in records if r.feedback is not None]
    return WindowMetrics(
        n=len(records),
        recall_at_1=_mean(collect(lambda r: recall_at_k(r, 1))),
        recall_at_3=_mean(collect(lambda r: recall_at_k(r, 3))),
        recall_at_5=_mean(collect(lambda r: recall_at_k(r, 5))),
        mrr=_mean(collect(reciprocal_rank)),
        citation_coverage=(len(cited) / len(answered)) if answered else None,
        citation_grounded=(len(grounded) / len(all_citations))
        if all_citations else None,
        abstention_rate=(sum(r.abstained for r in records) / len(records))
        if records else 0.0,
        latency_p50=percentile(latencies, 50),
        latency_p95=percentile(latencies, 95),
        latency_mean=_mean(latencies),
        mean_top_score=_mean([r.scores[0] for r in records if r.scores]),
        feedback_positive_rate=(sum(1 for f in feedback if f > 0) / len(feedback))
        if feedback else None,
        labelled=sum(1 for r in records if r.relevant_ids),
    )
