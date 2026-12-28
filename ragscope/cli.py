"""CLI: generate synthetic logs, analyze JSONL, write HTML dashboard."""
from __future__ import annotations

import argparse
import pathlib
import sys

from .alerts import compare_windows
from .benchmark import run_benchmark
from .dashboard import render_dashboard
from .generator import generate
from .logs import dump_jsonl, parse_jsonl
from .metrics import WindowMetrics


def _summary(label: str, m: WindowMetrics) -> str:
    def f(v, spec="{:.3f}"):
        return "n/a" if v is None else spec.format(v)
    return (f"{label}: n={m.n} recall@1={f(m.recall_at_1)} "
            f"recall@5={f(m.recall_at_5)} MRR={f(m.mrr)} "
            f"citation={f(m.citation_coverage)} "
            f"abstain={f(m.abstention_rate)} "
            f"p50={f(m.latency_p50, '{:.0f}')}ms "
            f"p95={f(m.latency_p95, '{:.0f}')}ms")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragscope", description=__doc__)
    parser.add_argument("--generate", metavar="DIR",
                        help="write synthetic window1.jsonl/window2.jsonl")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--before", metavar="JSONL")
    parser.add_argument("--after", metavar="JSONL")
    parser.add_argument("--html", metavar="FILE", help="write dashboard HTML")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args(argv)

    if args.benchmark:
        print(run_benchmark(seed=args.seed).text)
        return 0
    if args.generate:
        before, after = generate(seed=args.seed)
        out = pathlib.Path(args.generate)
        out.mkdir(parents=True, exist_ok=True)
        (out / "window1.jsonl").write_text(dump_jsonl(before), encoding="utf-8")
        (out / "window2.jsonl").write_text(dump_jsonl(after), encoding="utf-8")
        print(f"wrote {len(before)} + {len(after)} synthetic log lines to {out}")
        return 0
    if args.before and args.after:
        try:
            parsed_b = parse_jsonl(pathlib.Path(args.before).read_text(encoding="utf-8"))
            parsed_a = parse_jsonl(pathlib.Path(args.after).read_text(encoding="utf-8"))
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for label, parsed in (("before", parsed_b), ("after", parsed_a)):
            if parsed.bad_lines:
                print(f"warning: {parsed.bad_lines} malformed lines in {label}",
                      file=sys.stderr)
        m_b, m_a, alerts = compare_windows(parsed_b.records, parsed_a.records)
        print(_summary("window 1", m_b))
        print(_summary("window 2", m_a))
        if alerts:
            for alert in alerts:
                print(f"ALERT [{alert.severity}] {alert.message}")
        else:
            print("No regression alerts.")
        if args.html:
            pathlib.Path(args.html).write_text(
                render_dashboard(m_b, m_a, alerts, parsed_a.records),
                encoding="utf-8")
            print(f"dashboard written to {args.html}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
