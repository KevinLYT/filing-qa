import unittest

from prepare_data import DATA
from scope_audit import scalar_candidate, scope_rows


class ScopeAuditTests(unittest.TestCase):
    def test_textual_evidence_and_missing_disclosures_are_not_scalars(self):
        self.assertEqual(scalar_candidate("judgment_or_direction", "Yes. One customer accounted for 16%."), ("", ""))
        self.assertEqual(scalar_candidate("zero_if_undisclosed", "0"), ("", ""))
        self.assertEqual(scalar_candidate("paired_quantities", "20% in 2021 and 23% in 2022."), ("", ""))
        self.assertEqual(scalar_candidate("bare_ratio", "-0.02"), ("-0.02", "ratio"))

    def test_audit_preserves_frozen_ids_and_keeps_future_candidates_out(self):
        audit = list(scope_rows(DATA))
        self.assertEqual(len(audit), 150)
        self.assertEqual(sum(row["doc_type"] == "10k" for row in audit), 112)
        self.assertEqual(sum(row["question_split"] == "development" for row in audit), 7)
        self.assertEqual(sum(row["question_split"] == "held_out" for row in audit), 26)
        candidates = [row for row in audit if row["candidate_unit"]]
        self.assertEqual(len(candidates), 20)
        self.assertTrue(all(row["question_split"] == "excluded" for row in candidates))
        pepsi = next(row for row in candidates if row["question_id"] == "financebench_id_01328")
        self.assertEqual((pepsi["candidate_value"], pepsi["candidate_unit"]), ("411", "USD_millions"))


if __name__ == "__main__":
    unittest.main()
