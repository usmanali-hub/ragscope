import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ragscope import (LogRecord, compare_windows, compute_metrics, dump_jsonl,
                      generate, naive_averages_report, parse_jsonl, percentile,
                      psi, render_dashboard)
from ragscope.benchmark import run_benchmark
from ragscope.cli import main
from ragscope.metrics import recall_at_k, reciprocal_rank


def rec(**kw):
    base = dict(query="q", retrieved_ids=("a", "b", "c"), scores=(0.9, 0.8, 0.7),
                relevant_ids=("b",), answer="ans", citations=("b",),
                latency_ms=100.0, feedback=1, abstained=False)
    base.update(kw)
    return LogRecord(**base)


class TestLogs(unittest.TestCase):
    def test_parse_basic(self):
        r = parse_jsonl(json.dumps({"query": "x", "retrieved": [{"id": "d1", "score": 0.5}],
                                    "answer": "a", "citations": ["d1"], "latency_ms": 42}))
        self.assertEqual(len(r.records), 1)
        self.assertEqual(r.records[0].retrieved_ids, ("d1",))
        self.assertEqual(r.records[0].latency_ms, 42.0)

    def test_bad_lines_counted_not_fatal(self):
        r = parse_jsonl('{"query": "x"}\nnot json\n{"no_query": 1}\n')
        self.assertEqual(len(r.records), 1)
        self.assertEqual(r.bad_lines, 2)

    def test_blank_lines_skipped(self):
        self.assertEqual(parse_jsonl("\n\n").bad_lines, 0)

    def test_bare_id_retrieved(self):
        r = parse_jsonl('{"query": "x", "retrieved": ["d1", "d2"]}')
        self.assertEqual(r.records[0].retrieved_ids, ("d1", "d2"))

    def test_abstained_inferred_from_empty_answer(self):
        r = parse_jsonl('{"query": "x", "answer": ""}')
        self.assertTrue(r.records[0].abstained)

    def test_roundtrip(self):
        records = [rec(), rec(query="y", abstained=True, answer="")]
        back = parse_jsonl(dump_jsonl(records)).records
        self.assertEqual([r.query for r in back], ["q", "y"])
        self.assertEqual(back[0].citations, ("b",))


class TestMetrics(unittest.TestCase):
    def test_recall_at_1_miss(self):
        self.assertEqual(recall_at_k(rec(), 1), 0.0)

    def test_recall_at_3_hit(self):
        self.assertEqual(recall_at_k(rec(), 3), 1.0)

    def test_recall_partial(self):
        r = rec(relevant_ids=("b", "z"))
        self.assertEqual(recall_at_k(r, 3), 0.5)

    def test_recall_no_ground_truth_none(self):
        self.assertIsNone(recall_at_k(rec(relevant_ids=()), 3))

    def test_rr_rank2(self):
        self.assertEqual(reciprocal_rank(rec()), 0.5)

    def test_rr_absent(self):
        self.assertEqual(reciprocal_rank(rec(relevant_ids=("z",))), 0.0)

    def test_rr_no_ground_truth(self):
        self.assertIsNone(reciprocal_rank(rec(relevant_ids=())))

    def test_percentile_p50(self):
        self.assertEqual(percentile([10, 20, 30, 40], 50), 20)

    def test_percentile_p95(self):
        self.assertEqual(percentile(list(range(1, 101)), 95), 95)

    def test_percentile_empty(self):
        self.assertIsNone(percentile([], 95))

    def test_percentile_single(self):
        self.assertEqual(percentile([7], 95), 7)

    def test_psi_identical_near_zero(self):
        values = [i / 100 for i in range(100)]
        self.assertLess(psi(values, values), 0.01)

    def test_psi_shifted_large(self):
        before = [0.8 + i / 1000 for i in range(100)]
        after = [0.2 + i / 1000 for i in range(100)]
        self.assertGreater(psi(before, after), 0.25)

    def test_psi_too_few_points(self):
        self.assertIsNone(psi([0.1, 0.2], [0.3]))

    def test_psi_constant(self):
        self.assertEqual(psi([0.5] * 20, [0.5] * 20), 0.0)

    def test_compute_metrics_counts(self):
        m = compute_metrics([rec(), rec(abstained=True, answer="")])
        self.assertEqual(m.n, 2)
        self.assertEqual(m.abstention_rate, 0.5)

    def test_citation_coverage_excludes_abstained(self):
        m = compute_metrics([rec(), rec(abstained=True, answer="", citations=())])
        self.assertEqual(m.citation_coverage, 1.0)

    def test_citation_grounded(self):
        m = compute_metrics([rec(citations=("b", "not-retrieved"))])
        self.assertEqual(m.citation_grounded, 0.5)

    def test_no_labels_recall_none(self):
        m = compute_metrics([rec(relevant_ids=())])
        self.assertIsNone(m.recall_at_5)
        self.assertEqual(m.labelled, 0)

    def test_feedback_rate(self):
        m = compute_metrics([rec(feedback=1), rec(feedback=-1), rec(feedback=None)])
        self.assertEqual(m.feedback_positive_rate, 0.5)

    def test_latency_percentiles_in_metrics(self):
        m = compute_metrics([rec(latency_ms=float(i)) for i in range(1, 101)])
        self.assertEqual(m.latency_p95, 95.0)

    def test_empty_window(self):
        m = compute_metrics([])
        self.assertEqual(m.n, 0)
        self.assertIsNone(m.recall_at_5)


class TestGeneratorAlerts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before, cls.after = generate(seed=7, per_window=200)
        cls.m_b, cls.m_a, cls.alerts = compare_windows(cls.before, cls.after)

    def test_deterministic(self):
        again_b, _ = generate(seed=7, per_window=200)
        self.assertEqual(self.before[0], again_b[0])

    def test_different_seed_differs(self):
        other_b, _ = generate(seed=8, per_window=200)
        self.assertNotEqual(self.before[0].latency_ms, other_b[0].latency_ms)

    def test_window_sizes(self):
        self.assertEqual((len(self.before), len(self.after)), (200, 200))

    def test_planted_recall_drop(self):
        self.assertGreater(self.m_b.recall_at_5 - self.m_a.recall_at_5, 0.5)

    def test_planted_latency_rise(self):
        self.assertGreater(self.m_a.latency_p95, self.m_b.latency_p95 * 2)

    def test_alerts_fire(self):
        self.assertGreaterEqual(len(self.alerts), 5)

    def test_recall_alert_present(self):
        self.assertTrue(any(a.metric == "recall@5" for a in self.alerts))

    def test_latency_alert_present(self):
        self.assertTrue(any(a.metric == "latency p95" for a in self.alerts))

    def test_psi_alert_present(self):
        self.assertTrue(any(a.metric == "score PSI" for a in self.alerts))

    def test_no_alerts_when_same_window(self):
        _, _, alerts = compare_windows(self.before, self.before)
        self.assertEqual(alerts, [])

    def test_naive_baseline_no_alerts(self):
        naive = naive_averages_report(self.before + self.after)
        self.assertEqual(naive["alerts"], [])
        self.assertEqual(naive["queries"], 400)

    def test_naive_baseline_has_averages(self):
        naive = naive_averages_report(self.before + self.after)
        self.assertIsNotNone(naive["mean_latency_ms"])


class TestDashboardBenchmarkCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before, cls.after = generate(seed=7, per_window=50)
        cls.m_b, cls.m_a, cls.alerts = compare_windows(cls.before, cls.after)
        cls.html = render_dashboard(cls.m_b, cls.m_a, cls.alerts, cls.after)

    def test_html_doctype(self):
        self.assertTrue(self.html.startswith("<!DOCTYPE html>"))

    def test_html_no_external_assets(self):
        self.assertNotIn("http://", self.html)
        self.assertNotIn("https://", self.html)
        self.assertNotIn("<script", self.html)

    def test_html_shows_alerts(self):
        self.assertIn("recall@5 fell", self.html)

    def test_html_shows_metrics(self):
        self.assertIn("Recall@5", self.html)
        self.assertIn("Latency p95", self.html)

    def test_html_escapes_query(self):
        evil = [rec(query="<script>alert(1)</script>")]
        html = render_dashboard(self.m_b, self.m_a, [], evil)
        self.assertNotIn("<script>alert", html)
        self.assertIn("&lt;script&gt;", html)

    def test_html_no_alerts_banner(self):
        html = render_dashboard(self.m_b, self.m_b, [])
        self.assertIn("No regression alerts", html)

    def test_benchmark_alert_contrast(self):
        report = run_benchmark()
        self.assertGreater(report.alerts, 0)
        self.assertEqual(report.naive_alerts, 0)

    def test_benchmark_text_table(self):
        self.assertIn("| Recall@5 |", run_benchmark().text)

    def test_cli_benchmark(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["--benchmark"]), 0)
        self.assertIn("ragscope alerts", buf.getvalue())

    def test_cli_generate_and_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["--generate", tmp]), 0)
            self.assertTrue((Path(tmp) / "window1.jsonl").exists())
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["--before", str(Path(tmp) / "window1.jsonl"),
                             "--after", str(Path(tmp) / "window2.jsonl"),
                             "--html", str(Path(tmp) / "dash.html")])
            self.assertEqual(code, 0)
            self.assertIn("ALERT", buf.getvalue())
            self.assertIn("Recall@5", (Path(tmp) / "dash.html").read_text())

    def test_cli_missing_file(self):
        self.assertEqual(main(["--before", "/nope.jsonl", "--after", "/nope2.jsonl"]), 2)

    def test_cli_help_returns_zero(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main([]), 0)


if __name__ == "__main__":
    unittest.main()
