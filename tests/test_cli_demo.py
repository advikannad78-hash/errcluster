"""End-to-end CLI tests for errcluster analyze, compare, and demo commands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "errcluster", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_version_and_help() -> None:
    ver = _run_cli("--version")
    assert ver.returncode == 0
    assert "errcluster 0.1.0" in ver.stdout

    hlp = _run_cli("--help")
    assert hlp.returncode == 0
    assert "analyze" in hlp.stdout
    assert "compare" in hlp.stdout
    assert "demo" in hlp.stdout


def test_cli_demo_analyze_compare_pipeline(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo_out"
    res = _run_cli("demo", "--out-dir", str(demo_dir), "--backend", "pure")
    assert res.returncode == 0, res.stderr
    assert "Generated errcluster demo" in res.stdout

    for expected_file in (
        "llm_eval_failures.jsonl",
        "baseline_eval.jsonl",
        "candidate_eval.jsonl",
        "classifier_eval.csv",
        "report.html",
        "report.json",
        "summary.md",
        "classifier_report.html",
        "comparison_report.html",
        "comparison.md",
    ):
        assert (demo_dir / expected_file).exists(), f"missing {expected_file}"

    # Verify JSON payload structure
    payload = json.loads((demo_dir / "report.json").read_text(encoding="utf-8"))
    assert payload["failure_count"] > 0
    assert payload["selected_k"] >= 2
    assert len(payload["clusters"]) == payload["selected_k"]

    # Re-run `analyze` with fixed K and explicit outputs
    out_html = tmp_path / "custom.html"
    out_json = tmp_path / "custom.json"
    out_md = tmp_path / "custom.md"
    an = _run_cli(
        "analyze",
        str(demo_dir / "llm_eval_failures.jsonl"),
        "-k",
        "5",
        "--backend",
        "pure",
        "--out",
        str(out_html),
        "--json-out",
        str(out_json),
        "--markdown-out",
        str(out_md),
    )
    assert an.returncode == 0, an.stderr
    assert out_html.exists() and out_json.exists() and out_md.exists()
    custom = json.loads(out_json.read_text(encoding="utf-8"))
    assert custom["selected_k"] == 5

    # Re-run `compare`
    comp_html = tmp_path / "comp.html"
    comp_json = tmp_path / "comp.json"
    cp = _run_cli(
        "compare",
        str(demo_dir / "baseline_eval.jsonl"),
        str(demo_dir / "candidate_eval.jsonl"),
        "--backend",
        "pure",
        "--out",
        str(comp_html),
        "--json-out",
        str(comp_json),
    )
    assert cp.returncode == 0, cp.stderr
    assert comp_html.exists() and comp_json.exists()
    comp_data = json.loads(comp_json.read_text(encoding="utf-8"))
    assert comp_data["pass_rate_delta"] > 0
    assert len(comp_data["fixed_ids"]) > 0
    assert len(comp_data["regressed_ids"]) > 0
