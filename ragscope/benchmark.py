"""Planted-regression benchmark: ragscope alerts vs naive averages."""
from __future__ import annotations

from dataclasses import dataclass

from .alerts import compare_windows, naive_averages_report
from .generator import generate
from .metrics import psi


@dataclass
class Report:
    text: str
    alerts: int
    naive_alerts: int


def run_benchmark(seed: int = 7, per_window: int = 200) -> Report:
    before, after = generate(seed=seed, per_window=per_window)
    m_b, m_a, alerts = compare_windows(before, after)
    naive = naive_averages_report(before + after)
    drift = psi([s for r in before for s in r.scores],
                [s for r in after for s in r.scores])

    def f(v, spec="{:.3f}"):
        return "n/a" if v is None else spec.format(v)

    lines = [
        f"Synthetic logs (seed {seed}): {per_window} healthy + "
        f"{per_window} regressed queries, planted regression in window 2 "
        f"(relevant docs buried, latency up, scores shifted).",
        "",
        "| Metric | Window 1 (healthy) | Window 2 (regressed) |",
        "|---|---|---|",
        f"| Recall@1 | {f(m_b.recall_at_1)} | {f(m_a.recall_at_1)} |",
        f"| Recall@5 | {f(m_b.recall_at_5)} | {f(m_a.recall_at_5)} |",
        f"| MRR | {f(m_b.mrr)} | {f(m_a.mrr)} |",
        f"| Citation coverage | {f(m_b.citation_coverage)} | {f(m_a.citation_coverage)} |",
        f"| Abstention rate | {f(m_b.abstention_rate)} | {f(m_a.abstention_rate)} |",
        f"| Latency p50 (ms) | {f(m_b.latency_p50, '{:.0f}')} | {f(m_a.latency_p50, '{:.0f}')} |",
        f"| Latency p95 (ms) | {f(m_b.latency_p95, '{:.0f}')} | {f(m_a.latency_p95, '{:.0f}')} |",
        f"| Score PSI (w1 vs w2) | - | {f(drift)} |",
        "",
        f"ragscope alerts: {len(alerts)}",
    ]
    lines += [f"- [{a.severity}] {a.message}" for a in alerts]
    lines += [
        "",
        "Naive averages-only baseline (both windows pooled, the report "
        "with no window split and no ground truth):",
        f"- queries {naive['queries']}, mean latency "
        f"{naive['mean_latency_ms']:.0f} ms, mean top score "
        f"{naive['mean_top_score']:.3f}, positive feedback "
        f"{naive['positive_feedback_rate']:.3f}",
        f"- alerts: {len(naive['alerts'])} (structurally always empty: "
        "no before/after comparison, recall never computed, so the "
        "planted recall collapse is invisible in this report)",
    ]
    return Report("\n".join(lines), len(alerts), len(naive["alerts"]))


def main() -> None:
    print(run_benchmark().text)


if __name__ == "__main__":
    main()
