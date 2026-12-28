"""ragscope: RAG run-log analyzer with regression alerts and dashboard."""
from .alerts import Alert, compare_windows, naive_averages_report
from .dashboard import render_dashboard
from .generator import generate
from .logs import LogRecord, dump_jsonl, parse_jsonl
from .metrics import WindowMetrics, compute_metrics, percentile, psi

__all__ = ["Alert", "LogRecord", "WindowMetrics", "compare_windows",
           "compute_metrics", "dump_jsonl", "generate",
           "naive_averages_report", "parse_jsonl", "percentile", "psi",
           "render_dashboard"]
__version__ = "0.1.0"
