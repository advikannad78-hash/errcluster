"""errcluster: Auto-Failure Clustering & Error Analyst for ML / LLM Evals."""

from errcluster.analyzer import analyze_file, analyze_records, render_markdown_summary
from errcluster.compare import compare_files, compare_records
from errcluster.loader import load_eval_records
from errcluster.models import (
    AnalysisReport,
    ClusterInfo,
    ClusterPoint,
    ComparisonReport,
    ConfusionSummary,
    EvalRecord,
    FailureRecord,
    FailureTaxonomyResult,
)
from errcluster.report import render_comparison_html, render_html_report

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnalysisReport",
    "ClusterInfo",
    "ClusterPoint",
    "ComparisonReport",
    "ConfusionSummary",
    "EvalRecord",
    "FailureRecord",
    "FailureTaxonomyResult",
    "analyze_file",
    "analyze_records",
    "compare_files",
    "compare_records",
    "load_eval_records",
    "render_comparison_html",
    "render_html_report",
    "render_markdown_summary",
]
