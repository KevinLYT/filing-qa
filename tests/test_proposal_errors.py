import unittest

from proposal_errors import categorize


def classify_attempt(system="B1", outcome="incorrect", diag=None, score=None, trace=None, flags=""):
    diagnostics = {"last_route_reason": "", "runtime_checks_failed": "0", "citation_status": "not_applicable",
                   "reference_literals_in_visible_text": "complete_path_present", "arithmetic_mismatches": "0"}
    diagnostics.update(diag or {})
    previous = {"evidence_flags": flags, "calculation_case_evidence": "", "observed_disposition": outcome}
    return categorize({"system": system, "outcome": outcome, **(score or {})}, diagnostics, previous, trace or {})[:2]


class ProposalErrorsTest(unittest.TestCase):
    def test_invisible_citation_does_not_explain_a_numeric_miss_or_undo_a_pass(self):
        diag = {"citation_status": "fail"}
        for outcome, expected in [("incorrect", "undetermined"), ("correct", "not_applicable")]:
            with self.subTest(outcome=outcome):
                primary, signals = classify_attempt(outcome=outcome, diag=diag)
                self.assertEqual(primary[0], expected)
                self.assertEqual(signals["citation"], ["failed_final_citation_audit"])

    def test_retrieval_proxy_requires_a_refusal_statement_and_incomplete_visible_operands(self):
        trace = {"explanation": "The inventory figure is not provided in the excerpt."}
        gap = {"reference_literals_in_visible_text": "no_complete_annotated_path"}
        primary, _ = classify_attempt(outcome="refusal", diag=gap, trace=trace)
        self.assertEqual((primary[0], primary[2]), ("retrieval", "corroborated_proxy"))
        self.assertEqual(classify_attempt(outcome="refusal", trace=trace)[0][0], "undetermined")
        self.assertEqual(classify_attempt(outcome="refusal", diag=gap)[0][0], "undetermined")

    def test_final_route_distinguishes_budget_from_verifier_rejection(self):
        diag = {"runtime_checks_failed": "2", "last_route_reason": "Budget exhausted."}
        primary, signals = classify_attempt("Ours", "refusal", diag, trace={"end_reason": "tool_limit"})
        self.assertEqual(primary[:2], ("outside_taxonomy", "budget_exhausted"))
        self.assertTrue(signals["citation"])
        diag["last_route_reason"] = "Citation checks failed for net income."
        primary, _ = classify_attempt("Ours", "refusal", diag, trace={"end_reason": "verification_failed"})
        self.assertEqual(primary[:2], ("citation", "final_verifier_rejection"))

    def test_scale_conflict_needs_an_explicit_correct_prose_amount(self):
        ref = {"within_official_tolerance": True, "unit": "USD_millions", "value": "381.603"}
        score = {"reference_recalculation": ref}
        trace = {"value": 381603, "unit": "USD_millions", "explanation": "Operating cash flow was $381,603,000."}
        self.assertEqual(classify_attempt(score=score, trace=trace)[0][:2], ("arithmetic", "reported_currency_scale"))
        trace["explanation"] = "Operating cash flow was $381,603,000 million."
        self.assertEqual(classify_attempt(score=score, trace=trace)[0][0], "undetermined")

    def test_runtime_errors_and_baselines_do_not_imply_retrieval_failure(self):
        diag = {"reference_literals_in_visible_text": "no_complete_annotated_path"}
        primary, signals = classify_attempt(outcome="parse_error", diag=diag)
        self.assertEqual(primary[0], "outside_taxonomy")
        self.assertTrue(signals["retrieval"])
        self.assertEqual(classify_attempt(system="B0")[0][:2], ("undetermined", "question_only"))

    def test_signed_primary_annotation_has_priority_and_requires_evidence(self):
        diag = {"manual_primary_cause": "arithmetic", "manual_reviewer": "Reviewer A", "manual_notes": "See step 3."}
        self.assertEqual(classify_attempt(diag=diag)[0][:3], ("arithmetic", "signed_primary_review", "reviewer"))
        diag["manual_notes"] = ""
        with self.assertRaises(ValueError):
            classify_attempt(diag=diag)

    def test_guard_against_correct_scoring_unit_is_a_protocol_conflict(self):
        wrong_guard = "The question requests percent, but the plan specifies percentage_points."
        trace = {"question": "Answer in units of percents.", "graph_events": [{"event": "route", "reason": wrong_guard}]}
        score = {"reference_recalculation": {"unit": "percentage_points"}}
        primary, signals = classify_attempt("NoVerifier", "refusal", {"last_route_reason": wrong_guard}, score, trace)
        self.assertEqual(primary[:2], ("outside_taxonomy", "protocol_unit_guard_conflict"))
        self.assertFalse(signals["arithmetic"])
        diag = {"last_route_reason": "Citation checks failed for net income.", "runtime_checks_failed": "2"}
        primary, _ = classify_attempt("Ours", "refusal", diag, score, trace)
        self.assertEqual(primary[0], "citation")

    def test_returned_unit_follows_question_despite_conflicting_scoring_unit(self):
        score = {"numeric_comparison": {"predicted": "-0.1", "predicted_unit": "percent", "gold": "0.2",
                                        "gold_unit": "percentage_points", "reason": "incompatible_units"}}
        trace = {"messages": [{"role": "user", "content": "Answer in units of percents.\n\nFiling excerpts:"}]}
        primary, signals = classify_attempt(score=score, trace=trace)
        self.assertEqual(primary[:2], ("outside_taxonomy", "question_scoring_unit_conflict"))
        self.assertIn("outside tolerance", primary[3])
        self.assertFalse(signals["arithmetic"])


if __name__ == "__main__":
    unittest.main()
