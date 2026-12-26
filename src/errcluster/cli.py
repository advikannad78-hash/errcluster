"""Command-line interface for errcluster."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from errcluster import __version__
from errcluster.analyzer import analyze_file, render_markdown_summary
from errcluster.compare import compare_files, render_comparison_markdown
from errcluster.demo import run_demo
from errcluster.report import render_comparison_html, render_html_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="errcluster",
        description="Auto-Failure Clustering & Error Analyst for ML and LLM Evaluations.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_analyze = sub.add_parser(
        "analyze",
        help="Cluster failures, classify root-cause modes, and generate reports from an eval log.",
    )
    p_analyze.add_argument("input", help="Path to evaluation log (JSONL, JSON, CSV, or TSV).")
    p_analyze.add_argument("--format", choices=["jsonl", "json", "csv", "tsv"], default=None, help="Explicit input format override.")
    p_analyze.add_argument("--out", default=None, help="Output path for interactive HTML report.")
    p_analyze.add_argument("--json-out", default=None, help="Output path for structured JSON report.")
    p_analyze.add_argument("--markdown-out", default=None, help="Output path for Markdown summary.")
    p_analyze.add_argument("--threshold", type=float, default=0.5, help="Score threshold below which a record is a failure (default: 0.5).")
    p_analyze.add_argument("-k", "--clusters", type=int, default=None, help="Fix exact number of clusters instead of auto-K silhouette selection.")
    p_analyze.add_argument("--k-min", type=int, default=2, help="Minimum K for auto-K silhouette search (default: 2).")
    p_analyze.add_argument("--k-max", type=int, default=8, help="Maximum K for auto-K silhouette search (default: 8).")
    p_analyze.add_argument("--backend", choices=["auto", "pure", "sklearn"], default="auto", help="Compute backend (default: auto).")
    p_analyze.add_argument("--seed", type=int, default=42, help="Random seed for deterministic clustering (default: 42).")
    p_analyze.add_argument("--max-reps", type=int, default=3, help="Representative examples per cluster (default: 3).")
    p_analyze.add_argument("--confusion", action="store_true", help="Force confusion matrix computation even if labels look wide.")
    p_analyze.add_argument("--title", default=None, help="Custom title for HTML report.")

    # compare
    p_compare = sub.add_parser(
        "compare",
        help="Compare baseline vs candidate eval logs to surface fixed and regressed clusters.",
    )
    p_compare.add_argument("baseline", help="Path to baseline eval log.")
    p_compare.add_argument("candidate", help="Path to candidate eval log.")
    p_compare.add_argument("--format", choices=["jsonl", "json", "csv", "tsv"], default=None, help="Explicit input format override.")
    p_compare.add_argument("--out", default=None, help="Output path for interactive comparison HTML report.")
    p_compare.add_argument("--json-out", default=None, help="Output path for JSON comparison output.")
    p_compare.add_argument("--markdown-out", default=None, help="Output path for Markdown diff summary.")
    p_compare.add_argument("--threshold", type=float, default=0.5, help="Score threshold for failures (default: 0.5).")
    p_compare.add_argument("-k", "--clusters", type=int, default=None, help="Fix K for both runs.")
    p_compare.add_argument("--k-min", type=int, default=2, help="Minimum K for auto-K (default: 2).")
    p_compare.add_argument("--k-max", type=int, default=8, help="Maximum K for auto-K (default: 8).")
    p_compare.add_argument("--backend", choices=["auto", "pure", "sklearn"], default="auto", help="Compute backend (default: auto).")
    p_compare.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Write realistic synthetic LLM + classifier eval logs and build interactive reports.",
    )
    p_demo.add_argument(
        "--out-dir",
        default="errcluster_demo",
        help="Directory to write sample data and generated HTML/JSON/Markdown reports.",
    )
    p_demo.add_argument("--backend", choices=["auto", "pure", "sklearn"], default="auto", help="Compute backend (default: auto).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        report = analyze_file(
            args.input,
            fmt=args.format,
            threshold=args.threshold,
            k=args.clusters,
            k_min=args.k_min,
            k_max=args.k_max,
            backend=args.backend,
            seed=args.seed,
            max_representatives=args.max_reps,
            force_confusion=args.confusion,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(render_html_report(report, title=args.title), encoding="utf-8")
        if args.json_out:
            j_path = Path(args.json_out)
            j_path.parent.mkdir(parents=True, exist_ok=True)
            j_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        if args.markdown_out:
            m_path = Path(args.markdown_out)
            m_path.parent.mkdir(parents=True, exist_ok=True)
            m_path.write_text(render_markdown_summary(report), encoding="utf-8")

        print(render_markdown_summary(report))
        if args.out:
            print(f"HTML report saved to: {args.out}")
        if args.json_out:
            print(f"JSON report saved to: {args.json_out}")
        return 0

    if args.command == "compare":
        comp = compare_files(
            args.baseline,
            args.candidate,
            fmt=args.format,
            threshold=args.threshold,
            k=args.clusters,
            k_min=args.k_min,
            k_max=args.k_max,
            backend=args.backend,
            seed=args.seed,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(render_comparison_html(comp), encoding="utf-8")
        if args.json_out:
            j_path = Path(args.json_out)
            j_path.parent.mkdir(parents=True, exist_ok=True)
            j_path.write_text(json.dumps(comp.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        if args.markdown_out:
            m_path = Path(args.markdown_out)
            m_path.parent.mkdir(parents=True, exist_ok=True)
            m_path.write_text(render_comparison_markdown(comp), encoding="utf-8")

        print(render_comparison_markdown(comp))
        if args.out:
            print(f"Comparison HTML report saved to: {args.out}")
        if args.json_out:
            print(f"Comparison JSON saved to: {args.json_out}")
        return 0

    if args.command == "demo":
        artifacts = run_demo(out_dir=args.out_dir, backend=args.backend)
        print(f"Generated errcluster demo (synthetic/illustrative datasets) in: {args.out_dir}")
        for name, path in artifacts.items():
            print(f"  - {name}: {path}")
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
