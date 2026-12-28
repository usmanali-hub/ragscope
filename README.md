# ragscope

Live RAG quality dashboard: feed it JSONL query logs from two time windows and it computes recall@k, MRR, citation coverage, abstention rate, latency percentiles and score-distribution drift (PSI), flags regressions window-over-window, and renders one self-contained HTML dashboard. Python standard library only.

## How it works

1. **Ingest** (`ragscope/logs.py`) — one JSON object per line: `query`, `retrieved` (doc ids + scores), optional `relevant_ids` ground truth, `answer`, `citations`, `latency_ms`, `feedback`, `abstained`, `ts`. Malformed lines are counted and reported, not fatal. Unknown fields are ignored.
2. **Metrics** (`ragscope/metrics.py`) — per window: recall@1/3/5 and MRR (only over records with ground truth; `n/a` rather than a guessed number when there is none), citation coverage (answered with ≥1 citation), citation groundedness (citations that were actually retrieved), abstention rate, latency p50/p95/mean (nearest-rank), mean top score, positive-feedback rate, and PSI between the two windows' score distributions.
3. **Alerts** (`ragscope/alerts.py`) — window 2 vs window 1 against explicit thresholds: recall@5/recall@1/MRR/citation-coverage drop ≥ 0.10, abstention rise ≥ 0.10, latency p95 rise ≥ 25%, score PSI ≥ 0.20. Thresholds are defaults in code, not learned; tune them per system.
4. **Dashboard** (`ragscope/dashboard.py`) — a single HTML file, inline CSS, no external assets, no JavaScript. Alert banners, metric table for both windows, sample queries (HTML-escaped).
5. **Synthetic generator** (`ragscope/generator.py`) — seeded log generator with a planted regression in window 2 (relevant docs buried below the top ranks, latency up, scores shifted down, fewer citations, more abstentions) so detection can be tested against a known truth.

## Results

Planted-regression benchmark, seed 7: 200 healthy + 200 regressed synthetic queries, 2 relevant docs per query (so recall@1 has a ceiling of 0.500 by construction). The data is synthetic and self-authored; it proves the detection wiring against a known regression, not detection rates on production logs.

| Metric | Window 1 (healthy) | Window 2 (regressed) |
|---|---|---|
| Recall@1 | 0.427 | 0.000 |
| Recall@5 | 1.000 | 0.105 |
| MRR | 0.927 | 0.102 |
| Citation coverage | 0.942 | 0.544 |
| Abstention rate | 0.055 | 0.255 |
| Latency p50 (ms) | 332 | 1079 |
| Latency p95 (ms) | 505 | 1528 |
| Score PSI (w1 vs w2) | - | 6.151 |

ragscope raises **7 alerts** on this pair (recall@5, recall@1, MRR and citation coverage critical; abstention, latency p95 and PSI warning) — every planted degradation is flagged, and comparing a window against itself raises 0 alerts (covered by a test).

Baseline contrast — the naive averages-only report (both windows pooled, no window split, no ground truth, the report many teams actually look at):

- queries 400, mean latency 727 ms, mean top score 0.764, positive feedback 0.571
- alerts: **0**, structurally always empty: with no before/after comparison and recall never computed, the planted recall collapse (1.000 → 0.105) is invisible in this report. The pooled mean latency (727 ms) also hides that p95 tripled (505 → 1528 ms); a mean over a pooled window is where regressions go to hide.

Reading the numbers honestly:

- The regression is planted and large (recall@5 −0.895). Catching it shows the metrics and thresholds are wired correctly; it says nothing about catching a subtle 3-point drift in noisy real logs, where window size and threshold choice dominate.
- PSI = 6.151 is huge because the planted score distributions barely overlap. The 0.1/0.25 PSI bands are a rule of thumb borrowed from credit scoring, labelled as such in code; treat PSI here as a drift alarm, not a calibrated probability.
- Recall/MRR need `relevant_ids` ground truth in the logs. Most production RAG logs do not have it; without it ragscope reports `n/a` for recall and leans on citation coverage, abstention, latency and PSI, which need no labels.

Reproduce: `python3 -m ragscope.benchmark`

## Failure modes

- **No ground truth, no recall.** Without labelled relevance, retrieval quality is inferred from proxies (citations, abstention, feedback, score drift), all of which can move for other reasons — a prompt change can cut citation coverage while retrieval is fine.
- **Threshold alerts, not statistics.** No significance testing: a small window can trip a 0.10 recall-drop alert on noise, and a slow drift under the thresholds every window never fires. Window size is the operator's responsibility.
- **PSI binning sensitivity.** Equal-width bins over window 1's range; a few outlier scores stretch the bins and mute PSI, and scores outside the range pile into edge bins. Smoothing keeps empty bins from exploding the log ratio but also caps how large PSI can get.
- **Citation groundedness is shallow.** It checks the cited doc id was retrieved, not that the answer is supported by the cited text. Faithfulness needs an entailment check this tool does not do.
- **Batch, not live serving.** ragscope analyzes log files you give it; it does not tail a stream, store history, or page anyone. "Live" means you can run it on fresh logs and open the dashboard, not that it is a monitoring service.
- **Synthetic benchmark.** Template queries, planted relevance, clean fields. Real logs have missing latencies, duplicate queries, bot traffic and schema drift; the parser tolerates malformed lines but cannot fix semantics.
- **Feedback is sparse and biased** in real logs; the positive-feedback rate is reported, never alerted on, for that reason.

## Design decisions

- **Two windows, always.** Every metric is computed per window and compared; the pooled-average baseline is included in the benchmark precisely to show what pooling hides.
- **`n/a` over invented numbers.** Missing ground truth, missing latency, empty windows all surface as `n/a`/counts, never as zeros that look like measurements.
- **Self-contained HTML.** One file, inline CSS, no JS, no external requests — the dashboard can be attached to a ticket or opened offline, and query text is HTML-escaped before rendering.
- **Standard library only.** JSON, statistics and HTML by hand; nothing to install. The cost is no charts beyond CSS bars and no streaming ingestion.

## How to run

Requires Python 3.10+. No dependencies to install.

```bash
# Planted-regression benchmark vs naive-averages baseline
python3 -m ragscope.benchmark

# Generate synthetic logs (seeded) and analyze them
python3 -m ragscope --generate examples
python3 -m ragscope --before examples/window1.jsonl --after examples/window2.jsonl --html examples/dashboard.html

# Your own logs: same two flags with your JSONL files
python3 -m ragscope --before last-week.jsonl --after this-week.jsonl --html dashboard.html

# Tests (52)
python3 -m unittest discover -s tests
```

As a library:

```python
from ragscope import parse_jsonl, compare_windows, render_dashboard

before = parse_jsonl(open("window1.jsonl").read()).records
after = parse_jsonl(open("window2.jsonl").read()).records
m_before, m_after, alerts = compare_windows(before, after)
open("dashboard.html", "w").write(render_dashboard(m_before, m_after, alerts, after))
```

## Limits

Synthetic benchmark data, batch log analysis only, no live serving, no answer-faithfulness scoring, no significance testing. It flags that quality moved and by how much; why it moved is still an investigation.
