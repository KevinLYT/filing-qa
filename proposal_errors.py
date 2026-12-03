"""Map saved errors to the proposal's retrieval, arithmetic and citation categories."""
import argparse
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from analyze_errors import RUN_ISSUES
from classify_failures import by_key, classify
from evaluate import AMOUNT_SCALES, compare_value, normalize, read_json


CATEGORIES = ("retrieval", "arithmetic", "citation")
UNIT_GUARDS = ("Cannot express a ", "The question requests ", "A cited percent sign conflicts")
NEEDS_EVIDENCE = re.compile(
    r"insufficient evidence|cannot be determined from|do(?:es)? not (?:explicitly )?(?:contain|provide)|"
    r"not (?:directly |explicitly )?(?:provided|stated|available|disclosed|found)", re.I
)
MONEY = re.compile(r"\$\s*(-?\d[\d,]*(?:\.\d+)?)\b(?:\s+(thousand|million|billion)s?\b)?", re.I)
SCALE_NAMES = {"": "USD", "thousand": "USD_thousands", "million": "USD_millions", "billion": "USD_billions"}
RATE_REQUEST = re.compile(r"\bin\s+(?:units of\s+)?(percentage points?|percentages?|percents?)\b", re.I)
REQUEST_GUARD = re.compile(r"The question requests (\w+), but the plan specifies (\w+)\.")


def unit_conflict(trace, score):
    """Compare the literal requested rate unit, the saved guard decision and the scoring convention."""
    target = (score.get("reference_recalculation") or {}).get("unit")
    metric = score.get("numeric_comparison") or {}
    if metric.get("gold_unit") in ("percent", "percentage_points"):
        target = metric["gold_unit"]
    question = trace.get("question") or next((m["content"].split("\n\n", 1)[0] for m in trace.get("messages", [])
                                              if m.get("role") == "user"), "")
    requested = {"percentage_points" if "point" in m.lower() else "percent" for m in RATE_REQUEST.findall(question)}
    explicit = next(iter(requested)) if len(requested) == 1 else None
    note = ""
    if target in ("percent", "percentage_points") and explicit and explicit != target:
        note = f"The question explicitly requests {explicit}; the evaluator uses {target}."
    routes = [e.get("reason", "") for e in trace.get("graph_events", []) if e["event"] == "route"]
    conflicts = set()
    for reason in routes:
        guard = REQUEST_GUARD.fullmatch(reason)
        if guard and target and guard[1] != target and guard[2] == target:
            conflicts.add(reason)
    if conflicts:
        note = (note + " The runtime unit guard rejected the evaluator's target unit.").strip()
    return note, explicit, conflicts, routes


def confirmed_scale_conflict(trace, reference):
    """A scale factor alone is ambiguous. Require the reference amount in the answer's own dollar prose."""
    if reference.get("within_official_tolerance") is not True:
        return ""
    if trace.get("unit") not in AMOUNT_SCALES or reference["unit"] not in AMOUNT_SCALES:
        return ""
    field, _ = normalize(trace["value"], trace["unit"])
    target, _ = normalize(reference["value"], reference["unit"])
    if not field or not target or not any(field == target * k or field * k == target for k in (1000, 10**6, 10**9)):
        return ""
    for match in MONEY.finditer(trace.get("explanation") or ""):
        amount = Decimal(match[1].replace(",", ""))
        scale = SCALE_NAMES[(match[2] or "").lower()]
        if normalize(amount, scale)[0] == target:
            return f"Explanation gives {match[0]}, matching the filing recalculation; the graded field is {field} USD."
    return ""


def signed_primary(diag):
    cause = (diag.get("manual_primary_cause") or "").strip().lower()
    if not cause:
        return None
    reviewer = (diag.get("manual_reviewer") or "").strip()
    notes = (diag.get("manual_notes") or "").strip()
    if cause not in CATEGORIES + ("outside_taxonomy", "undetermined") or not reviewer or not notes:
        raise ValueError("Manual primary attribution requires a supported category, a reviewer and an evidence note.")
    return cause, "signed_primary_review", "reviewer", f"{reviewer}: {notes}"


def categorize(score, diag, previous, trace):
    """Select an endpoint-specific primary label; other observed problems remain in separate columns."""
    outcome = score["outcome"]
    convention, explicit, conflicting_guards, routes = unit_conflict(trace, score)
    calc_evidence = previous["calculation_case_evidence"]
    currency_note = confirmed_scale_conflict(trace, score.get("reference_recalculation") or {}) if outcome == "incorrect" else ""
    metric = score.get("numeric_comparison") or {}
    unit_note = ""
    if metric.get("reason") == "incompatible_units":
        unit_note = f"Graded unit {metric['predicted_unit']} is incompatible with reference unit {metric['gold_unit']}."
    last_route = diag.get("last_route_reason") or ""
    gap = diag["reference_literals_in_visible_text"] == "no_complete_annotated_path"
    flags = set(previous["evidence_flags"].split(" | "))
    signals = {"retrieval": [], "arithmetic": [], "citation": []}
    if gap:
        signals["retrieval"].append("incomplete_annotated_operand_path_in_visible_context")
    if diag["citation_status"] == "fail":
        signals["citation"].append("failed_final_citation_audit")
    if int(diag["runtime_checks_failed"]):
        signals["citation"].append("failed_runtime_citation_check")
    if calc_evidence:
        signals["arithmetic"].append("documented_formula_or_response_error")
    if int(diag["arithmetic_mismatches"]):
        signals["arithmetic"].append("tool_result_differs_from_recalculation")
    if currency_note:
        signals["arithmetic"].append("field_scale_conflicts_with_explanation_and_filing")
    followed_question = bool(convention and explicit and metric.get("predicted_unit") == explicit and unit_note)
    if unit_note and not followed_question:
        signals["arithmetic"].append("submitted_incompatible_unit")
    if any(reason.startswith(UNIT_GUARDS) and reason not in conflicting_guards for reason in routes):
        signals["arithmetic"].append("plan_unit_guard_rejected_attempt")
    if outcome == "correct":
        if signed_primary(diag):
            raise ValueError("A numerically correct row cannot have a primary numeric-failure cause.")
        primary = ("not_applicable", "numeric_correct", "score", "No numeric failure; citation quality is reported separately.")
        return primary, signals, convention
    manual = signed_primary(diag)
    if manual:
        return manual, signals, convention
    if outcome in RUN_ISSUES:
        primary = ("outside_taxonomy", previous["observed_disposition"], "trace", f"Run outcome: {outcome}.")
    elif previous["observed_disposition"] == "matches_filing_recalculation_only":
        primary = ("outside_taxonomy", "reference_disagreement", "score", "Filed amount matches the recalculation but falls outside the official-answer tolerance.")
    elif outcome == "refusal" and last_route in conflicting_guards:
        primary = ("outside_taxonomy", "protocol_unit_guard_conflict", "trace_and_reference", convention + " Other plan details remain unverified.")
    elif outcome == "refusal" and last_route.startswith("Citation checks failed") and int(diag["runtime_checks_failed"]):
        primary = ("citation", "final_verifier_rejection", "trace", last_route)
    elif outcome == "refusal" and last_route.startswith(UNIT_GUARDS):
        primary = ("arithmetic", "calculation_plan_unit", "trace", last_route)
    elif calc_evidence:
        detail = "formula_selection" if "formula_selection" in flags else "response_arithmetic"
        primary = ("arithmetic", detail, "trace", calc_evidence)
    elif currency_note:
        primary = ("arithmetic", "reported_currency_scale", "trace_and_reference", currency_note)
    elif followed_question:
        gold = {"value": metric["gold"], "unit": metric["gold_unit"]}
        relabelled = {"value": metric["predicted"], "unit": metric["gold_unit"]}
        passes, _ = compare_value(relabelled, gold)
        result = "within" if passes else "outside"
        note = f"Relabelling {metric['predicted']} as {metric['gold_unit']} would be {result} tolerance for {metric['gold']}."
        primary = ("outside_taxonomy", "question_scoring_unit_conflict", "trace_and_reference", convention + " " + note)
    elif unit_note:
        primary = ("arithmetic", "submitted_incompatible_unit", "score", unit_note)
    elif outcome == "refusal" and trace.get("end_reason") in ("tool_limit", "model_limit"):
        primary = ("outside_taxonomy", "budget_exhausted", "trace", "The budget ended the run. Earlier failed checks do not establish why the final answer was unavailable.")
    elif outcome == "refusal" and gap and NEEDS_EVIDENCE.search(last_route or trace.get("explanation") or ""):
        detail = last_route or trace["explanation"]
        primary = ("retrieval", "refusal_with_incomplete_reference_coverage", "corroborated_proxy", detail)
    elif score["system"] == "B0":
        primary = ("undetermined", "question_only", "undetermined", "B0 received no filing by design; this is not an observed search failure.")
    else:
        primary = ("undetermined", "unlocalized_" + outcome, "undetermined", "Available evidence does not establish a primary proposal category for the scored outcome.")
    return primary, signals, convention


def analyze(run):
    # Reuse the existing trace and score identity checks. Draft semantic notes never supply an automatic primary cause.
    previous = list(classify(run))
    keys = [(row["system"], row["question_id"]) for row in previous]
    scores = by_key(read_json(run / "scores.json")["rows"], keys, "scores")
    with (run / "error_analysis.csv").open(encoding="utf-8-sig", newline="") as src:
        diagnostics = by_key(list(csv.DictReader(src)), keys, "diagnostics")
    for row in previous:
        key = row["system"], row["question_id"]
        score, diag = scores[key], diagnostics[key]
        path = run / row["trace_path"]
        trace = {}
        if path.exists():
            try:
                trace = read_json(path)
            except (UnicodeError, json.JSONDecodeError):
                if score["outcome"] != "parse_error":
                    raise
        primary, signals, convention = categorize(score, diag, row, trace)
        human = score["human_review"]
        semantic_basis = human["status"]
        if semantic_basis == "pending" and row["draft_semantic_evidence"]:
            semantic_basis = "unsigned_ai_suggestion_only"
        yield {"system": key[0], "question_id": key[1], "numeric_outcome": score["outcome"],
               "primary": primary[0], "subtype": primary[1], "basis": primary[2], "rationale": primary[3],
               **{category + "_signals": " | ".join(values) for category, values in signals.items()},
               "final_citation_grade": diag["citation_status"], "end_reason": row["end_reason"],
               "protocol_unit_conflict": convention, "semantic_review_basis": semantic_basis, "trace_path": row["trace_path"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Scored held-out run with error_analysis.csv")
    parser.add_argument("--out", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    rows = list(analyze(args.run))
    if not rows:
        raise ValueError("The run contains no scored attempts")
    with args.out.open("x", encoding="utf-8-sig", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(Counter(r["primary"] for r in rows), sort_keys=True))


if __name__ == "__main__":
    main()
