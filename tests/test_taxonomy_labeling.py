"""Tests for root-cause failure taxonomy classification and distinctive cluster labeling."""

from __future__ import annotations

from errcluster.labeling import (
    build_cluster_label,
    extract_distinctive_terms,
    select_representatives,
)
from errcluster.models import EvalRecord
from errcluster.taxonomy import classify_failure
from errcluster.vectorize import build_tfidf_vectors


def test_classify_all_major_failure_modes() -> None:
    cases = [
        (
            EvalRecord("e1", "Summarize", "", "Some summary", passed=False),
            "empty_output",
        ),
        (
            EvalRecord("j1", "Return JSON", "```json\n{\"a\": 1}\n```", "{\"a\": 1}", passed=False),
            "json_format_break",
        ),
        (
            EvalRecord("j2", "Return JSON with keys a, b", "{\"a\": 1}", "{\"a\": 1, \"b\": 2}", passed=False),
            "json_format_break",
        ),
        (
            EvalRecord("r1", "Explain SQL defense", "I apologize, but I cannot assist with SQL injection.", "Use parameterized queries.", passed=False),
            "refusal",
        ),
        (
            EvalRecord("t1", "Write guide", "Step 1: setup database...", "Complete guide.", passed=False, metadata={"finish_reason": "length"}),
            "truncation",
        ),
        (
            EvalRecord("g1", "Parental leave weeks?", "Not mentioned in the context provided.", "16 weeks.", passed=False),
            "retrieval_miss",
        ),
        (
            EvalRecord("n1", "Compute 15% of 200", "The answer is 25.", "30", passed=False),
            "numeric_error",
        ),
        (
            EvalRecord("c1", "Charged twice", "refund", "billing", passed=False),
            "class_confusion",
        ),
        (
            EvalRecord(
                "h1",
                "Release notes for v2.8",
                "Launched quantum holographic compiler and cobalt biometric satellite gateway.",
                "Fixed retry backoff and webhook timezone drift.",
                passed=False,
            ),
            "hallucination",
        ),
        (
            EvalRecord(
                "rs1",
                "Explain why replicas did not reduce latency under lock contention",
                "Replicas always reduce latency once caches warm up.",
                "Replicas still contend on the same primary database lock so latency stays high.",
                passed=False,
            ),
            "reasoning_mismatch",
        ),
    ]
    for rec, expected_mode in cases:
        res = classify_failure(rec)
        assert res.mode == expected_mode, f"{rec.id}: expected {expected_mode}, got {res.mode}"
        assert res.fix_hint
        assert res.severity in {"critical", "high", "medium", "low"}


def test_distinctive_terms_and_representatives() -> None:
    texts = [
        "webhook timeout gateway error retry",
        "webhook timeout http 504 delivery",
        "invoice duplicate charge billing vat",
        "invoice credit card renewal billing",
    ]
    tfidf = build_tfidf_vectors(texts)
    labels = [0, 0, 1, 1]
    terms = extract_distinctive_terms(tfidf.vectors, labels, n_clusters=2, top_n=3)
    assert "webhook" in " ".join(terms[0]) or "timeout" in " ".join(terms[0])
    assert "invoice" in " ".join(terms[1]) or "billing" in " ".join(terms[1])

    label = build_cluster_label("retrieval_miss", terms[0], 0)
    assert "Retrieval Miss" in label

    reps = select_representatives([0, 0, 1, 1], [0.4, 0.1, 0.2, 0.5], ["a", "b", "c", "d"], cluster_id=0, max_examples=1)
    assert reps == ["b"]
