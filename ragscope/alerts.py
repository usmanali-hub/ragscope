"""Window-over-window regression alerts, plus the naive baseline."""
from __future__ import annotations

from dataclasses import dataclass

from .logs import LogRecord
from .metrics import WindowMetrics, compute_metrics, psi

# Thresholds are defaults, exposed so a team can tune them; they are not
# learned from data.
RECALL_DROP = 0.10
MRR_DROP = 0.10
CITATION_DROP = 0.10
ABSTENTION_RISE = 0.10
LATENCY_P95_RISE = 0.25   # relative
PSI_ALERT = 0.20


@dataclass(frozen=True)
class Alert:
    metric: str
    before: float
    after: float
    message: str
    severity: str = "warning"  # warning | critical


def compare_windows(before: list[LogRecord],
                    after: list[LogRecord]) -> tuple[WindowMetrics, WindowMetrics, list[Alert]]:
    m_before, m_after = compute_metrics(before), compute_metrics(after)
    alerts: list[Alert] = []

    def drop(metric: str, b: float | None, a: float | None, limit: float):
        if b is not None and a is not None and b - a >= limit:
            alerts.append(Alert(metric, b, a,
                                f"{metric} fell {b:.3f} -> {a:.3f} "
                                f"(-{b - a:.3f})",
                                "critical" if b - a >= 2 * limit else "warning"))

    drop("recall@5", m_before.recall_at_5, m_after.recall_at_5, RECALL_DROP)
    drop("recall@1", m_before.recall_at_1, m_after.recall_at_1, RECALL_DROP)
    drop("MRR", m_before.mrr, m_after.mrr, MRR_DROP)
    drop("citation coverage", m_before.citation_coverage,
         m_after.citation_coverage, CITATION_DROP)
    if m_after.abstention_rate - m_before.abstention_rate >= ABSTENTION_RISE:
        alerts.append(Alert(
            "abstention rate", m_before.abstention_rate, m_after.abstention_rate,
            f"abstention rate rose {m_before.abstention_rate:.3f} -> "
            f"{m_after.abstention_rate:.3f}"))
    if (m_before.latency_p95 and m_after.latency_p95
            and m_after.latency_p95 >= m_before.latency_p95 * (1 + LATENCY_P95_RISE)):
        alerts.append(Alert(
            "latency p95", m_before.latency_p95, m_after.latency_p95,
            f"latency p95 rose {m_before.latency_p95:.0f} ms -> "
            f"{m_after.latency_p95:.0f} ms", "warning"))
    drift = psi([s for r in before for s in r.scores],
                [s for r in after for s in r.scores])
    if drift is not None and drift >= PSI_ALERT:
        alerts.append(Alert("score PSI", 0.0, drift,
                            f"retrieval score distribution drift PSI={drift:.3f} "
                            f"(>= {PSI_ALERT} alert threshold)"))
    return m_before, m_after, alerts


def naive_averages_report(records: list[LogRecord]) -> dict:
    """Baseline: pooled averages only, no windows, no ground truth, no alerts.

    This is the report many teams actually look at. It cannot flag a
    regression by construction: there is no before/after comparison and
    recall is never computed, so a recall collapse is invisible in it.
    """
    latencies = [r.latency_ms for r in records if r.latency_ms is not None]
    scores = [r.scores[0] for r in records if r.scores]
    feedback = [r.feedback for r in records if r.feedback is not None]
    return {
        "queries": len(records),
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
        "mean_top_score": (sum(scores) / len(scores)) if scores else None,
        "positive_feedback_rate": (sum(1 for f in feedback if f > 0) / len(feedback))
        if feedback else None,
        "alerts": [],  # structurally always empty
    }
