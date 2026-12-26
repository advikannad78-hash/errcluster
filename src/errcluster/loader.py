"""Load JSONL, JSON, and CSV evaluation logs into normalized EvalRecord objects."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from errcluster.models import EvalRecord

_ID_KEYS = ("id", "example_id", "sample_id", "case_id", "item_id", "uid")
_PROMPT_KEYS = ("prompt", "input", "query", "question", "text", "instruction", "task")
_PRED_KEYS = ("prediction", "output", "response", "pred", "answer", "completion", "actual")
_EXP_KEYS = ("expected", "reference", "target", "label", "gold", "ground_truth", "ideal")
_SCORE_KEYS = ("score", "reward", "metric", "f1", "accuracy", "similarity")
_PASSED_KEYS = ("passed", "correct", "is_correct", "pass", "ok", "success", "matched")
_LATENCY_KEYS = ("latency_ms", "latency", "duration_ms", "elapsed_ms", "time_ms")
_MODEL_KEYS = ("model", "model_name", "engine", "provider", "run_model")
_META_KEYS = ("metadata", "meta", "extra", "tags")

_KNOWN_KEYS = set(
    _ID_KEYS
    + _PROMPT_KEYS
    + _PRED_KEYS
    + _EXP_KEYS
    + _SCORE_KEYS
    + _PASSED_KEYS
    + _LATENCY_KEYS
    + _MODEL_KEYS
    + _META_KEYS
)


def _first_present(raw: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in raw and raw[key] is not None and raw[key] != "":
            return raw[key]
    return None


def _parse_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "pass", "passed", "correct", "ok"}:
        return True
    if text in {"false", "0", "no", "n", "fail", "failed", "incorrect", "wrong", "error"}:
        return False
    return None


def _parse_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def normalize_record(raw: dict[str, Any], index: int = 0) -> EvalRecord:
    """Normalize a raw dictionary from JSONL/JSON/CSV into an EvalRecord."""
    # Case-insensitive key lookup fallback while preserving exact values
    lowered = {str(k).strip().lower(): v for k, v in raw.items()}

    rec_id = _first_present(lowered, _ID_KEYS)
    prompt = _first_present(lowered, _PROMPT_KEYS)
    prediction = _first_present(lowered, _PRED_KEYS)
    expected = _first_present(lowered, _EXP_KEYS)
    score = _parse_float(_first_present(lowered, _SCORE_KEYS))
    passed = _parse_bool(_first_present(lowered, _PASSED_KEYS))
    latency_ms = _parse_float(_first_present(lowered, _LATENCY_KEYS))
    model = _first_present(lowered, _MODEL_KEYS)

    # Allow explicit empty string prediction if key exists (important for empty_output detection)
    if prediction is None:
        for key in _PRED_KEYS:
            if key in lowered and lowered[key] is not None:
                prediction = lowered[key]
                break

    meta_raw = _first_present(lowered, _META_KEYS)
    metadata: dict[str, Any] = {}
    if isinstance(meta_raw, dict):
        metadata.update(meta_raw)
    elif isinstance(meta_raw, str) and meta_raw.strip().startswith("{"):
        try:
            parsed = json.loads(meta_raw)
            if isinstance(parsed, dict):
                metadata.update(parsed)
        except json.JSONDecodeError:
            metadata["raw_metadata"] = meta_raw
    elif meta_raw is not None:
        metadata["raw_metadata"] = meta_raw

    for key, value in lowered.items():
        if key not in _KNOWN_KEYS and value is not None and value != "":
            metadata.setdefault(key, value)

    if passed is None and score is None and expected is not None and prediction is not None:
        passed = _stringify(prediction).strip().lower() == _stringify(expected).strip().lower()

    return EvalRecord(
        id=_stringify(rec_id) if rec_id is not None else f"row-{index + 1:04d}",
        prompt=_stringify(prompt),
        prediction=_stringify(prediction),
        expected=_stringify(expected),
        score=score,
        passed=passed,
        latency_ms=latency_ms,
        model=_stringify(model) if model is not None else "default",
        metadata=metadata,
    )


def load_eval_records(path: str | Path, fmt: str | None = None) -> list[EvalRecord]:
    """Load evaluation records from a JSONL, JSON, or CSV file.

    Args:
        path: File path to load.
        fmt: Optional explicit format override ('jsonl', 'json', 'csv').
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {file_path}")

    detected = (fmt or file_path.suffix.lstrip(".")).lower()
    if detected in {"jsonl", "ndjson"}:
        records: list[EvalRecord] = []
        with file_path.open("r", encoding="utf-8-sig") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_no} of {file_path}: {exc}"
                    ) from exc
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Expected JSON object on line {line_no} of {file_path}, got {type(item).__name__}"
                    )
                records.append(normalize_record(item, index=len(records)))
        return records

    if detected == "json":
        with file_path.open("r", encoding="utf-8-sig") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            for list_key in ("records", "items", "results", "examples", "data", "failures"):
                if isinstance(payload.get(list_key), list):
                    payload = payload[list_key]
                    break
            else:
                raise ValueError(
                    f"JSON object in {file_path} does not contain a recognized list field"
                )
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {file_path}, got {type(payload).__name__}")
        return [
            normalize_record(item, index=i)
            for i, item in enumerate(payload)
            if isinstance(item, dict)
        ]

    if detected in {"csv", "tsv"}:
        delimiter = "\t" if detected == "tsv" else ","
        with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if not reader.fieldnames:
                return []
            return [normalize_record(row, index=i) for i, row in enumerate(reader)]

    raise ValueError(
        f"Unsupported file format '{detected}' for {file_path}. Use jsonl, json, csv, or tsv."
    )
