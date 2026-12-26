"""Rule-based and heuristic root-cause failure mode classification."""

from __future__ import annotations

import json
import re

from errcluster.models import EvalRecord, FailureTaxonomyResult
from errcluster.vectorize import tokenize_words

_REFUSAL_RE = re.compile(
    r"\b("
    r"i cannot|i can't|i am unable|i'm unable|unable to fulfill|cannot fulfill|"
    r"cannot comply|cannot assist|can't assist|cannot provide|can't provide|"
    r"as an ai|as a language model|against my guidelines|safety policy|"
    r"i apologize,?\s+but|sorry,?\s+i can(?:not|'t)|not able to help"
    r")\b",
    re.IGNORECASE,
)

_RETRIEVAL_RE = re.compile(
    r"\b("
    r"not mentioned in the context|not found in the provided|no information provided|"
    r"context does not contain|cannot find.*document|not enough context|"
    r"missing context|does not state|no relevant source|not in the passage|"
    r"insufficient context|unable to locate"
    r")\b",
    re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?%?(?![a-zA-Z0-9_])")
_REASONING_PROMPT_RE = re.compile(
    r"\b(explain|why|step by step|calculate|derive|prove|compare|tradeoff|because|therefore|if\s+.+\s+then)\b",
    re.IGNORECASE,
)
_JSON_PROMPT_RE = re.compile(r"\b(json|schema|yaml|xml|valid object|array of objects|markdown table)\b", re.IGNORECASE)
_CODE_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CLASS_LABEL_RE = re.compile(r"^[a-zA-Z0-9_\-./ ]{1,40}$")

FIX_HINTS: dict[str, str] = {
    "empty_output": (
        "Check stop-token configuration, max_tokens budget, timeout handling, and retry logic for blank responses."
    ),
    "json_format_break": (
        "Enforce structured output / JSON schema decoding, strip markdown fences in post-processing, and add 2 strict JSON few-shot examples."
    ),
    "refusal": (
        "Review safety-classifier over-triggering on benign prompts; clarify acceptable use in the system prompt and add false-positive refusal evals."
    ),
    "truncation": (
        "Increase max_tokens limit, instruct concise responses before elaboration, or split multi-part outputs into staged calls."
    ),
    "retrieval_miss": (
        "Inspect retriever top-k recall, chunk size/overlap, query rewriting, and hybrid BM25 + dense reranking before blaming generation."
    ),
    "numeric_error": (
        "Offload arithmetic/unit conversions to a calculator/code tool, request step-by-step verification, and check rounding/percentage conventions."
    ),
    "class_confusion": (
        "Inspect the confusion matrix for overlapping class boundaries; sharpen label definitions, add hard-negative examples, and rebalance minority classes."
    ),
    "hallucination": (
        "Ground responses with strict citation requirements, lower sampling temperature (0.0–0.2), and add an abstention rubric when evidence is absent."
    ),
    "reasoning_mismatch": (
        "Decompose multi-step prompts with explicit constraints/rubrics, include worked counter-examples, and verify intermediate conclusions."
    ),
    "unknown": (
        "Inspect representative examples manually to determine whether a new taxonomy rule or rubric dimension is needed."
    ),
}

MODE_SEVERITY: dict[str, str] = {
    "empty_output": "critical",
    "json_format_break": "critical",
    "hallucination": "high",
    "refusal": "high",
    "numeric_error": "high",
    "retrieval_miss": "medium",
    "truncation": "medium",
    "reasoning_mismatch": "medium",
    "class_confusion": "medium",
    "unknown": "low",
}

MODE_LABELS: dict[str, str] = {
    "empty_output": "Empty Output",
    "json_format_break": "JSON / Format Break",
    "refusal": "Refusal",
    "truncation": "Truncation",
    "retrieval_miss": "Retrieval Miss",
    "numeric_error": "Numeric Error",
    "class_confusion": "Class Confusion",
    "hallucination": "Hallucination",
    "reasoning_mismatch": "Reasoning Mismatch",
    "unknown": "Other / Unknown",
}


def _try_parse_json(text: str) -> tuple[bool, object | None]:
    stripped = text.strip()
    if not stripped:
        return False, None
    try:
        return True, json.loads(stripped)
    except json.JSONDecodeError:
        return False, None


def _extract_numbers(text: str) -> list[float]:
    nums: list[float] = []
    for raw in _NUMBER_RE.findall(text):
        cleaned = raw.replace(",", "").rstrip("%")
        try:
            nums.append(float(cleaned))
        except ValueError:
            continue
    return nums


def _looks_truncated(pred: str, expected: str, meta: dict) -> tuple[bool, list[str]]:
    evidence: list[str] = []
    finish_reason = str(meta.get("finish_reason", meta.get("stop_reason", ""))).lower()
    if finish_reason in {"length", "max_tokens", "truncated", "token_limit"}:
        evidence.append(f"finish_reason={finish_reason}")
        return True, evidence

    stripped = pred.rstrip()
    if stripped.endswith(("...", "…")):
        evidence.append("ends_with_ellipsis")
        return True, evidence
    if stripped.count("{") > stripped.count("}") and "{" in stripped:
        evidence.append("unclosed_brace")
        return True, evidence
    if stripped.count("[") > stripped.count("]") and "[" in stripped:
        evidence.append("unclosed_bracket")
        return True, evidence
    if stripped.count("```") % 2 == 1:
        evidence.append("unclosed_code_fence")
        return True, evidence
    if (
        len(stripped) >= 120
        and stripped[-1].isalnum()
        and len(expected) > 0
        and len(stripped) < len(expected) * 0.75
    ):
        evidence.append("cut_mid_sentence")
        return True, evidence
    return False, evidence


def _looks_like_class_label(record: EvalRecord) -> bool:
    exp = record.expected.strip()
    pred = record.prediction.strip()
    if not exp or not pred:
        return False
    if "\n" in exp or "\n" in pred:
        return False
    if len(exp.split()) > 4 or len(pred.split()) > 4:
        return False
    if not (_CLASS_LABEL_RE.match(exp) and _CLASS_LABEL_RE.match(pred)):
        return False
    # Exclude pure numeric answers or natural sentences ending with punctuation
    if _NUMBER_RE.fullmatch(exp) or _NUMBER_RE.fullmatch(pred):
        return False
    if exp.endswith(".") or pred.endswith("."):
        return False
    return True


def _check_json_format_break(record: EvalRecord) -> tuple[bool, list[str]]:
    pred = record.prediction.strip()
    exp = record.expected.strip()
    prompt = record.prompt
    expects_json = False

    if exp.startswith(("{", "[")) and exp.endswith(("}", "]")):
        ok_exp, exp_obj = _try_parse_json(exp)
        expects_json = ok_exp
    else:
        exp_obj = None

    if not expects_json and _JSON_PROMPT_RE.search(prompt) and "json" in prompt.lower():
        expects_json = True

    if not expects_json:
        return False, []

    evidence: list[str] = []
    ok_pred, pred_obj = _try_parse_json(pred)
    if not ok_pred:
        fence_match = _CODE_FENCE_JSON_RE.search(pred)
        if fence_match:
            inner_ok, _ = _try_parse_json(fence_match.group(1))
            if inner_ok:
                evidence.append("wrapped_in_markdown_fence")
                return True, evidence
        evidence.append("invalid_json_syntax")
        return True, evidence

    if exp_obj is not None:
        if type(pred_obj) is not type(exp_obj):
            evidence.append(f"type_mismatch:{type(pred_obj).__name__}_vs_{type(exp_obj).__name__}")
            return True, evidence
        if isinstance(exp_obj, dict) and isinstance(pred_obj, dict):
            missing_keys = sorted(set(exp_obj.keys()) - set(pred_obj.keys()))
            if missing_keys:
                evidence.append(f"missing_keys:{','.join(missing_keys[:4])}")
                return True, evidence
    return False, []


def _upgrade_severity(base: str, record: EvalRecord) -> str:
    if record.score is not None and record.score == 0.0 and base == "medium":
        if record.metadata.get("severity") == "critical" or record.metadata.get("priority") == "p0":
            return "critical"
    meta_sev = str(record.metadata.get("severity", "")).lower()
    if meta_sev in {"critical", "high", "medium", "low"}:
        return meta_sev
    return base


def classify_failure(record: EvalRecord) -> FailureTaxonomyResult:
    """Classify a failing EvalRecord into a root-cause failure mode."""
    pred = record.prediction.strip()
    exp = record.expected.strip()
    prompt = record.prompt.strip()
    meta = record.metadata

    # 0. Empty output
    if not pred:
        return FailureTaxonomyResult(
            mode="empty_output",
            confidence=0.98,
            severity=_upgrade_severity(MODE_SEVERITY["empty_output"], record),
            evidence=["blank_prediction"],
            fix_hint=FIX_HINTS["empty_output"],
        )

    # 1. Refusal
    refusal_match = _REFUSAL_RE.search(pred)
    if refusal_match and not _REFUSAL_RE.search(exp):
        return FailureTaxonomyResult(
            mode="refusal",
            confidence=0.92,
            severity=_upgrade_severity(MODE_SEVERITY["refusal"], record),
            evidence=[f"phrase:{refusal_match.group(0).lower()}"],
            fix_hint=FIX_HINTS["refusal"],
        )

    # 2. Retrieval miss
    retrieval_match = _RETRIEVAL_RE.search(pred)
    if retrieval_match:
        return FailureTaxonomyResult(
            mode="retrieval_miss",
            confidence=0.88,
            severity=_upgrade_severity(MODE_SEVERITY["retrieval_miss"], record),
            evidence=[f"phrase:{retrieval_match.group(0).lower()}"],
            fix_hint=FIX_HINTS["retrieval_miss"],
        )
    if meta.get("retrieved_recall") is not None:
        try:
            if float(meta["retrieved_recall"]) < 0.5:
                return FailureTaxonomyResult(
                    mode="retrieval_miss",
                    confidence=0.86,
                    severity=_upgrade_severity(MODE_SEVERITY["retrieval_miss"], record),
                    evidence=[f"retrieved_recall={meta['retrieved_recall']}"],
                    fix_hint=FIX_HINTS["retrieval_miss"],
                )
        except (TypeError, ValueError):
            pass

    # 3. JSON / format break (distinguish unclosed truncation if finish_reason=length)
    is_trunc, trunc_ev = _looks_truncated(pred, exp, meta)
    if is_trunc and "finish_reason=" in " ".join(trunc_ev):
        return FailureTaxonomyResult(
            mode="truncation",
            confidence=0.94,
            severity=_upgrade_severity(MODE_SEVERITY["truncation"], record),
            evidence=trunc_ev,
            fix_hint=FIX_HINTS["truncation"],
        )

    is_json_break, json_ev = _check_json_format_break(record)
    if is_json_break:
        # Unclosed JSON caused by truncation still reads clearly with both evidence tags
        if is_trunc and "wrapped_in_markdown_fence" not in json_ev and "missing_keys" not in " ".join(json_ev):
            return FailureTaxonomyResult(
                mode="truncation",
                confidence=0.82,
                severity=_upgrade_severity(MODE_SEVERITY["truncation"], record),
                evidence=trunc_ev + json_ev,
                fix_hint=FIX_HINTS["truncation"],
            )
        return FailureTaxonomyResult(
            mode="json_format_break",
            confidence=0.93,
            severity=_upgrade_severity(MODE_SEVERITY["json_format_break"], record),
            evidence=json_ev,
            fix_hint=FIX_HINTS["json_format_break"],
        )

    # 4. General truncation
    if is_trunc:
        return FailureTaxonomyResult(
            mode="truncation",
            confidence=0.85,
            severity=_upgrade_severity(MODE_SEVERITY["truncation"], record),
            evidence=trunc_ev,
            fix_hint=FIX_HINTS["truncation"],
        )

    # 5. Respect explicit ground-truth/judge tag if provided in metadata
    explicit_tag = str(meta.get("failure_type", meta.get("error_type", ""))).lower().strip()
    if explicit_tag in MODE_LABELS:
        return FailureTaxonomyResult(
            mode=explicit_tag,
            confidence=0.9,
            severity=_upgrade_severity(MODE_SEVERITY[explicit_tag], record),
            evidence=[f"metadata_tag:{explicit_tag}"],
            fix_hint=FIX_HINTS[explicit_tag],
        )

    # 6. Class confusion (short discrete label mismatch)
    if _looks_like_class_label(record) and pred.lower() != exp.lower():
        return FailureTaxonomyResult(
            mode="class_confusion",
            confidence=0.88,
            severity=_upgrade_severity(MODE_SEVERITY["class_confusion"], record),
            evidence=[f"{exp} -> {pred}"],
            fix_hint=FIX_HINTS["class_confusion"],
        )

    # 7. Numeric error
    if exp:
        exp_nums = _extract_numbers(exp)
        pred_nums = _extract_numbers(pred)
        if exp_nums and pred_nums:
            exp_set = {round(x, 4) for x in exp_nums}
            pred_set = {round(x, 4) for x in pred_nums}
            if not exp_set.issubset(pred_set):
                return FailureTaxonomyResult(
                    mode="numeric_error",
                    confidence=0.82,
                    severity=_upgrade_severity(MODE_SEVERITY["numeric_error"], record),
                    evidence=[f"expected_nums={sorted(exp_set)[:3]}", f"pred_nums={sorted(pred_set)[:3]}"],
                    fix_hint=FIX_HINTS["numeric_error"],
                )

    # 8. Hallucination vs Reasoning mismatch using token grounding overlap
    if exp:
        pred_toks = set(tokenize_words(pred))
        exp_toks = set(tokenize_words(exp))
        prompt_toks = set(tokenize_words(prompt))
        novel_toks = pred_toks - exp_toks - prompt_toks
        novel_ratio = len(novel_toks) / max(1, len(pred_toks))
        overlap_recall = len(pred_toks & exp_toks) / max(1, len(exp_toks))
        is_reasoning = bool(_REASONING_PROMPT_RE.search(prompt))

        if (
            (overlap_recall < 0.15 and novel_ratio >= 0.45 and len(pred_toks) >= 3)
            or (not is_reasoning and overlap_recall < 0.30 and novel_ratio >= 0.45 and len(pred_toks) >= 3)
        ):
            return FailureTaxonomyResult(
                mode="hallucination",
                confidence=0.72,
                severity=_upgrade_severity(MODE_SEVERITY["hallucination"], record),
                evidence=[
                    f"expected_overlap={overlap_recall:.2f}",
                    f"novel_term_ratio={novel_ratio:.2f}",
                ],
                fix_hint=FIX_HINTS["hallucination"],
            )

        if is_reasoning or overlap_recall >= 0.20:
            return FailureTaxonomyResult(
                mode="reasoning_mismatch",
                confidence=0.68,
                severity=_upgrade_severity(MODE_SEVERITY["reasoning_mismatch"], record),
                evidence=[f"expected_overlap={overlap_recall:.2f}"],
                fix_hint=FIX_HINTS["reasoning_mismatch"],
            )

    # 9. Fallback
    return FailureTaxonomyResult(
        mode="unknown",
        confidence=0.45,
        severity=_upgrade_severity(MODE_SEVERITY["unknown"], record),
        evidence=["no_strong_heuristic_match"],
        fix_hint=FIX_HINTS["unknown"],
    )
