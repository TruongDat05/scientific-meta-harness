"""Strict answer parsing, prediction-free metrics, and safe diagnostics.

Gold labels and raw answers stay in trusted memory. Standalone metric fixtures
count invalid answers as wrong; stage evaluation keeps them pending until a valid
answer or an explicitly permitted terminal fallback completes the record.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import statistics
from typing import Any

from .config import ProtocolConfig

PARSER_VERSION = "answer_parser_v1"
_ANSWER_RE = re.compile(r"Answer:\s*(yes|no)\b")


def parse_answer(raw: str) -> dict:
    """Strictly extract a terminal `Answer: yes|no` value.

    Returns {"prediction": "yes"|"no"|None, "parse_status": "parsed"|"invalid",
    "parse_reason": str}. Only the last terminal Answer marker is used.
    """
    if not isinstance(raw, str):
        return {"prediction": None, "parse_status": "invalid", "parse_reason": "not text"}
    matches = list(_ANSWER_RE.finditer(raw))
    if not matches:
        return {
            "prediction": None,
            "parse_status": "invalid",
            "parse_reason": "no Answer: marker",
        }
    last = matches[-1]
    prediction = last.group(1).lower()
    tail = raw[last.end():]
    if not re.fullmatch(r"[.\s]*", tail):
        return {
            "prediction": None,
            "parse_status": "invalid",
            "parse_reason": "Answer: marker is not terminal",
        }
    return {"prediction": prediction, "parse_status": "parsed", "parse_reason": "ok"}


def _bucket_for(chars: int, config: ProtocolConfig) -> str:
    for bucket in config._data["context_buckets"]:
        lo = bucket["min"]
        hi = bucket["max"]
        if lo is not None and chars < lo:
            continue
        if hi is not None and chars >= hi:
            continue
        return bucket["name"]
    return "other"


def _pct(sorted_values: list, pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = (len(sorted_values) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def _confusion_props(prediction: str | None, gold: bool) -> tuple[bool, bool]:
    """Return (correct, predicted_positive) given the parse-failure convention."""
    if prediction is None:
        # always wrong, mapped to the wrong class
        correct = False
        predicted_positive = not gold
        return correct, predicted_positive
    predicted_positive = prediction == "yes"
    correct = predicted_positive == gold
    return correct, predicted_positive


_COUNT_KEYS = ("tp", "fp", "tn", "fn", "correct", "total")


def new_metric_aggregate() -> dict:
    """Return an empty prediction-free accumulator suitable for private resume."""
    return {
        "records_total": 0,
        "records_parsed": 0,
        "parse_failures": 0,
        "correct": 0,
        "confusion": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "by_method": {},
        "by_context_bucket": {},
    }


def add_metric_record(aggregate: dict, rec: dict, config: ProtocolConfig, *, weight: int = 1) -> None:
    """Add one in-memory prediction to a prediction-free aggregate."""
    gold = bool(rec["label"])
    prediction = rec.get("prediction")
    if prediction in ("yes", "no"):
        aggregate["records_parsed"] += weight
    else:
        aggregate["parse_failures"] += weight
    corr, pred_pos = _confusion_props(prediction, gold)
    aggregate["records_total"] += weight
    aggregate["correct"] += weight * int(corr)
    outcome = (
        "tp" if pred_pos == gold and pred_pos
        else "fp" if pred_pos and not gold
        else "tn" if not pred_pos and not gold
        else "fn"
    )
    aggregate["confusion"][outcome] += weight

    method = rec["claim_type"]
    bucket = _bucket_for(int(rec["context_chars"]), config)
    for table_name, key in (("by_method", method), ("by_context_bucket", bucket)):
        store = aggregate[table_name].setdefault(
            key, {name: 0 for name in _COUNT_KEYS}
        )
        store[outcome] += weight
        store["correct"] += weight * int(corr)
        store["total"] += weight


def validate_metric_aggregate(aggregate: dict) -> None:
    """Fail closed when a durable aggregate is malformed or inconsistent."""
    if not isinstance(aggregate, dict) or set(aggregate) != {
        "records_total", "records_parsed", "parse_failures", "correct",
        "confusion", "by_method", "by_context_bucket",
    }:
        raise ValueError("evaluation aggregate has an invalid schema")
    scalar_keys = ("records_total", "records_parsed", "parse_failures", "correct")
    if any(
        isinstance(aggregate[key], bool)
        or not isinstance(aggregate[key], int)
        or aggregate[key] < 0
        for key in scalar_keys
    ):
        raise ValueError("evaluation aggregate counts must be non-negative integers")
    total = aggregate["records_total"]
    if aggregate["records_parsed"] + aggregate["parse_failures"] != total:
        raise ValueError("evaluation aggregate parse counts are inconsistent")
    if aggregate["correct"] > total:
        raise ValueError("evaluation aggregate correct count is inconsistent")
    confusion = aggregate["confusion"]
    if (
        not isinstance(confusion, dict)
        or set(confusion) != {"tp", "fp", "tn", "fn"}
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 0
               for v in confusion.values())
        or sum(confusion.values()) != total
        or aggregate["correct"] != confusion["tp"] + confusion["tn"]
    ):
        raise ValueError("evaluation aggregate confusion counts are inconsistent")
    for table_name in ("by_method", "by_context_bucket"):
        table = aggregate[table_name]
        if not isinstance(table, dict):
            raise ValueError(f"evaluation aggregate {table_name} must be an object")
        table_total = 0
        for key, counts in table.items():
            if (
                not isinstance(key, str)
                or not isinstance(counts, dict)
                or set(counts) != set(_COUNT_KEYS)
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 0
                       for v in counts.values())
                or sum(counts[name] for name in ("tp", "fp", "tn", "fn"))
                != counts["total"]
                or counts["correct"] > counts["total"]
                or counts["correct"] != counts["tp"] + counts["tn"]
            ):
                raise ValueError(f"evaluation aggregate {table_name} counts are inconsistent")
            table_total += counts["total"]
        if table_total != total:
            raise ValueError(f"evaluation aggregate {table_name} total is inconsistent")


def evaluate_aggregate(
    aggregate: dict,
    *,
    context_chars: list[int],
    request_bytes: list[int],
) -> dict:
    """Finalize exact metrics from aggregate prediction counts and safe sizes."""
    validate_metric_aggregate(aggregate)
    total = aggregate["records_total"]
    if len(context_chars) != total or len(request_bytes) != total:
        raise ValueError("evaluation aggregate size measurements are incomplete")
    tp = aggregate["confusion"]["tp"]
    fp = aggregate["confusion"]["fp"]
    tn = aggregate["confusion"]["tn"]
    fn = aggregate["confusion"]["fn"]
    accuracy = aggregate["correct"] / total if total else 0.0
    f1_yes = _f1(tp, fp, fn)
    f1_no = _f1(tn, fn, fp)
    macro_f1 = (f1_yes + f1_no) / 2.0

    sorted_ctx = sorted(context_chars)
    sorted_req = sorted(request_bytes)
    context_stats = {
        "mean": _mean(context_chars),
        "median": statistics.median(context_chars) if context_chars else 0.0,
        "p90": _pct(sorted_ctx, 0.90),
        "p95": _pct(sorted_ctx, 0.95),
    }
    request_stats = {
        "mean": _mean(request_bytes),
        "p95": _pct(sorted_req, 0.95),
    }

    def summarize(table: dict) -> dict:
        acc = table["correct"] / table["total"] if table["total"] else 0.0
        f1_y = _f1(table["tp"], table["fp"], table["fn"])
        f1_n = _f1(table["tn"], table["fn"], table["fp"])
        return {
            "accuracy": acc,
            "macro_f1": (f1_y + f1_n) / 2.0,
            "count": table["total"],
        }

    return {
        "schema_version": "evaluation_v1",
        "parser_version": PARSER_VERSION,
        "records_total": total,
        "records_parsed": aggregate["records_parsed"],
        "parse_failures": aggregate["parse_failures"],
        "parse_coverage": aggregate["records_parsed"] / total if total else 0.0,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "by_method": {k: summarize(v) for k, v in aggregate["by_method"].items()},
        "by_context_bucket": {
            k: summarize(v) for k, v in aggregate["by_context_bucket"].items()
        },
        "context_stats": context_stats,
        "request_bytes": request_stats,
        "integrity": {
            "context_count": len(context_chars),
            "request_count": len(request_bytes),
        },
    }


def evaluate_results(records: list[dict], config: ProtocolConfig) -> dict:
    aggregate = new_metric_aggregate()
    context_chars: list[int] = []
    request_bytes: list[int] = []
    for rec in records:
        add_metric_record(aggregate, rec, config)
        context_chars.append(int(rec["context_chars"]))
        request_bytes.append(int(rec["request_bytes"]))
    return evaluate_aggregate(
        aggregate, context_chars=context_chars, request_bytes=request_bytes
    )


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = tp + fp
    prec = tp / denom if denom else 0.0
    denom = tp + fn
    rec = tp / denom if denom else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------------------
# Proposer-safe diagnostics and opaque trace IDs
# ---------------------------------------------------------------------------


def classify_structural(output: Any, input_: Any, *, parser_failed: bool = False) -> dict:
    """Derive bounded proposer-safe structural categories from input/output.

    No record identity, label, or sensitive content is produced here.
    """
    requested_ids = set(getattr(input_, "requested_section_ids", ()))
    selected_ids = tuple(getattr(output, "selected_section_ids", ()))
    requested = len(requested_ids)
    selected = len(selected_ids)
    original_chars = sum(
        len(section.context_block())
        for section in getattr(input_, "paper_sections", ())
    )
    selected_chars = len(getattr(output, "context_text", ""))
    return {
        "requested_sections": requested,
        "selected_sections": selected,
        "original_context_chars": original_chars,
        "selected_context_chars": selected_chars,
        "omission": len(requested_ids - set(selected_ids)),
        "duplication": len(selected_ids) - len(set(selected_ids)),
        "truncation": int(selected_chars < original_chars),
        "parser_failure": int(parser_failed),
    }


def opaque_trace_id(seed_key: bytes, digest: str) -> str:
    """Non-reversible HMAC opaque identifier; key is unavailable to the proposer."""
    h = hmac.new(seed_key, digest.encode("utf-8"), hashlib.sha256)
    return f"trace:{h.hexdigest()[:24]}"
