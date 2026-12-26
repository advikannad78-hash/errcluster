"""Tests for JSONL/JSON/CSV evaluation log loader and schema normalization."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from errcluster.loader import load_eval_records, normalize_record


def test_normalize_aliases_and_metadata() -> None:
    raw = {
        "sample_id": "ex-10",
        "query": "What is 2+2?",
        "response": "5",
        "gold": "4",
        "reward": "0.1",
        "is_correct": "false",
        "duration_ms": "123.5",
        "model_name": "test-lm",
        "suite": "arithmetic",
        "metadata": '{"finish_reason": "stop"}',
    }
    rec = normalize_record(raw)
    assert rec.id == "ex-10"
    assert rec.prompt == "What is 2+2?"
    assert rec.prediction == "5"
    assert rec.expected == "4"
    assert rec.score == pytest.approx(0.1)
    assert rec.passed is False
    assert rec.is_failure() is True
    assert rec.latency_ms == pytest.approx(123.5)
    assert rec.model == "test-lm"
    assert rec.metadata["finish_reason"] == "stop"
    assert rec.metadata["suite"] == "arithmetic"


def test_empty_prediction_preserved() -> None:
    rec = normalize_record({"id": "e1", "prompt": "hi", "prediction": "", "expected": "hello", "passed": False})
    assert rec.prediction == ""
    assert rec.is_failure() is True


def test_load_jsonl(tmp_path: Path) -> None:
    fp = tmp_path / "eval.jsonl"
    rows = [
        {"id": "1", "prompt": "p1", "prediction": "a", "expected": "a", "passed": True},
        {"id": "2", "prompt": "p2", "prediction": "b", "expected": "c", "score": 0.2},
    ]
    fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    loaded = load_eval_records(fp)
    assert len(loaded) == 2
    assert loaded[0].is_failure() is False
    assert loaded[1].is_failure(threshold=0.5) is True


def test_load_json_wrapped(tmp_path: Path) -> None:
    fp = tmp_path / "eval.json"
    payload = {"results": [{"id": "a", "input": "q", "output": "x", "label": "y"}]}
    fp.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_eval_records(fp)
    assert len(loaded) == 1
    assert loaded[0].is_failure() is True


def test_load_csv(tmp_path: Path) -> None:
    fp = tmp_path / "eval.csv"
    with fp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "input", "prediction", "expected", "passed"])
        w.writeheader()
        w.writerow({"id": "c1", "input": "invoice error", "prediction": "billing", "expected": "billing", "passed": "true"})
        w.writerow({"id": "c2", "input": "charged twice", "prediction": "refund", "expected": "billing", "passed": "false"})
    loaded = load_eval_records(fp)
    assert len(loaded) == 2
    assert [r.is_failure() for r in loaded] == [False, True]


def test_loader_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_eval_records(tmp_path / "missing.jsonl")

    bad_ext = tmp_path / "data.parquet"
    bad_ext.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_eval_records(bad_ext)

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_eval_records(bad_jsonl)
