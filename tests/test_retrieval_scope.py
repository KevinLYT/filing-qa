import unittest

from audit_retrieval_scope import page_metrics


class RetrievalScopeTests(unittest.TestCase):
    def test_any_page_hit_can_differ_from_complete_page_coverage(self):
        annotations = [{"doc_name": "REPORT", "evidence_page_num": i} for i in (8, 9, 9)]
        hits = [("REPORT:p7:c1", 7), ("REPORT:p10:c1", 10), ("REPORT:p10:c2", 10)]
        result = page_metrics("REPORT", annotations, hits)
        self.assertEqual(result, {"annotated_pdf_pages": "[9, 10]", "hit_at_1": 0, "hit_at_4": 1, "all_pages_at_4": 0})

    def test_empty_retrieval_is_a_miss_and_the_fifth_chunk_cannot_count(self):
        annotations = [{"doc_name": "REPORT", "evidence_page_num": 0}]
        for hits in [[], [("REPORT:p2:c1", 2)] * 4 + [("REPORT:p1:c1", 1)]]:
            with self.subTest(hits=hits):
                result = page_metrics("REPORT", annotations, hits)
                self.assertEqual((result["hit_at_1"], result["hit_at_4"], result["all_pages_at_4"]), (0, 0, 0))

    def test_unscorable_annotations_are_rejected(self):
        for annotations in [[], [{"doc_name": "OTHER", "evidence_page_num": 0}],
                            [{"doc_name": "REPORT", "evidence_page_num": -1}]]:
            with self.subTest(annotations=annotations), self.assertRaises(ValueError):
                page_metrics("REPORT", annotations, [])
