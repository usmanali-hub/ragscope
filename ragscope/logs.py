"""Ingest JSONL RAG query logs.

One JSON object per line:
  {"query": str, "retrieved": [{"id": str, "score": float}, ...],
   "relevant_ids": [str, ...],        # optional ground truth
   "answer": str, "citations": [str, ...], "latency_ms": float,
   "feedback": 1 | -1 | null, "abstained": bool, "ts": str}
Unknown fields are ignored; malformed lines are counted, not fatal.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LogRecord:
    query: str
    retrieved_ids: tuple[str, ...] = ()
    scores: tuple[float, ...] = ()
    relevant_ids: tuple[str, ...] = ()
    answer: str = ""
    citations: tuple[str, ...] = ()
    latency_ms: float | None = None
    feedback: int | None = None
    abstained: bool = False
    ts: str = ""

    def to_json(self) -> dict:
        return {
            "query": self.query,
            "retrieved": [{"id": i, "score": s}
                          for i, s in zip(self.retrieved_ids, self.scores)],
            "relevant_ids": list(self.relevant_ids),
            "answer": self.answer, "citations": list(self.citations),
            "latency_ms": self.latency_ms, "feedback": self.feedback,
            "abstained": self.abstained, "ts": self.ts,
        }


@dataclass
class ParseResult:
    records: list[LogRecord] = field(default_factory=list)
    bad_lines: int = 0


def record_from_json(obj: dict) -> LogRecord:
    if not isinstance(obj, dict) or "query" not in obj:
        raise ValueError("log line must be an object with a query field")
    retrieved = obj.get("retrieved") or []
    ids, scores = [], []
    for item in retrieved:
        if isinstance(item, dict):
            ids.append(str(item.get("id", "")))
            scores.append(float(item.get("score", 0.0)))
        else:  # bare id string
            ids.append(str(item))
            scores.append(0.0)
    answer = str(obj.get("answer") or "")
    abstained = bool(obj.get("abstained", not answer))
    latency = obj.get("latency_ms")
    return LogRecord(
        query=str(obj["query"]), retrieved_ids=tuple(ids),
        scores=tuple(scores),
        relevant_ids=tuple(str(x) for x in (obj.get("relevant_ids") or [])),
        answer=answer,
        citations=tuple(str(x) for x in (obj.get("citations") or [])),
        latency_ms=None if latency is None else float(latency),
        feedback=obj.get("feedback"), abstained=abstained,
        ts=str(obj.get("ts") or ""),
    )


def parse_jsonl(text: str) -> ParseResult:
    result = ParseResult()
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            result.records.append(record_from_json(json.loads(line)))
        except (json.JSONDecodeError, ValueError, TypeError):
            result.bad_lines += 1
    return result


def dump_jsonl(records: list[LogRecord]) -> str:
    return "\n".join(json.dumps(r.to_json()) for r in records) + "\n"
