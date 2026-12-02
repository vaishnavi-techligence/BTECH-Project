"""
Unit and Integration Tests for SmartApply Skill Extraction Evaluation Framework.
Verifies metric formulas, 1-to-1 bipartite constraint, train/test split isolation,
annotation integrity, and real production extractor execution.
"""

import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rag_engine.matcher import SkillDecomposedMatcher
from evaluation.dataset_loaders import (
    extract_bio_spans,
    load_green_test,
    load_manual_annotations,
    load_skillspan_test,
)
from evaluation.extraction_metrics import (
    build_alias_normalizer,
    evaluate_core_vs_preferred,
    evaluate_extraction_records,
    one_to_one_semantic_match,
)


class _DummyEmbeddingHandler:
    """Deterministic unit-test embedding mock purely for testing 1-to-1 bipartite metric logic."""
    def encode_batch(self, texts):
        vecs = []
        for t in texts:
            low = t.lower()
            if "react" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "python" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return vecs


class TestSkillExtractionFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = SkillDecomposedMatcher()
        cls.alias_map = build_alias_normalizer(cls.matcher)

    def test_bio_span_reconstruction(self):
        tokens = ["Experience", "with", "React", "Native", "and", "Docker", "."]
        tags_all = ["O", "O", "B", "I", "O", "B", "O"]
        self.assertEqual(extract_bio_spans(tokens, tags_all), ["React Native", "Docker"])

        tags_green = ["O", "O", "B-SKILL", "I-SKILL", "O", "B-DOMAIN", "O"]
        self.assertEqual(extract_bio_spans(tokens, tags_green, tag_suffix="SKILL"), ["React Native"])

    def test_train_test_leakage_guard_blocks_non_test(self):
        with self.assertRaises(ValueError):
            load_skillspan_test(test_path="evaluation/data_cache/skillspan/train.json")
        with self.assertRaises(ValueError):
            load_green_test(test_path="evaluation/data_cache/green/dev.json")

    def test_public_test_splits_load_cleanly(self):
        ss_k = load_skillspan_test(mode="knowledge")
        gr = load_green_test(target_tags=("SKILL",))
        self.assertEqual(len(ss_k), 65)
        self.assertEqual(len(gr), 335)
        self.assertGreater(sum(len(d.gold_skills) for d in ss_k), 900)
        self.assertGreater(sum(len(d.gold_skills) for d in gr), 500)

    def test_manual_annotations_valid_and_split(self):
        docs = load_manual_annotations()
        resumes = [d for d in docs if d.doc_type == "resume"]
        jds = [d for d in docs if d.doc_type == "jd"]
        self.assertGreaterEqual(len(resumes), 5)
        self.assertGreaterEqual(len(jds), 8)
        for jd in jds:
            self.assertTrue(jd.core_skills)

    def test_one_to_one_semantic_match_no_double_counting(self):
        dummy_emb = _DummyEmbeddingHandler()
        preds = ["ReactJS UI", "React Components"]
        gold = ["React Frontend"]
        pairs = one_to_one_semantic_match(preds, gold, emb_handler=dummy_emb, threshold=0.80)
        # Strict 1-to-1 invariant: 2 similar predictions cannot double-match 1 gold item
        self.assertEqual(len(pairs), 1)

    def test_metric_calculations_exact_alias_semantic_and_noise(self):
        records = [
            {
                "doc_id": "d1",
                "doc_type": "jd",
                "gold_skills": ["React.js", "PostgreSQL", "Docker"],
                "pred_skills": ["ReactJS", "Postgres", "ensure", "React"],
                "elapsed_ms": 10.0,
            }
        ]
        res = evaluate_extraction_records(records, self.alias_map, emb_handler=None)
        self.assertAlmostEqual(res["exact"]["micro"]["f1"], 0.0)
        # ReactJS & React both normalize to react -> deduplicated pred_alias={'react', 'postgresql', 'ensure'} -> TP=2
        self.assertEqual(res["alias"]["micro"]["tp"], 2)
        self.assertEqual(res["noise_leakage"]["strict_noise_fp_count"], 1)

    def test_production_matcher_integration_and_core_preferred(self):
        sample_jd = (
            "Required Qualifications:\n"
            "- Strong proficiency in Python, FastAPI, and PostgreSQL.\n"
            "Nice to Have:\n"
            "- Familiarity with Kubernetes or Terraform is a plus.\n"
        )
        extracted = self.matcher._extract_skills(sample_jd)
        low = {s.lower() for s in extracted}
        self.assertIn("python", low)
        self.assertIn("fastapi", low)
        core, pref = self.matcher._classify_core_vs_preferred_skills(sample_jd, extracted)
        core_low = {s.lower() for s in core}
        pref_low = {s.lower() for s in pref}
        self.assertIn("python", core_low)
        self.assertTrue("kubernetes" in pref_low or "terraform" in pref_low)

    def test_core_preferred_evaluator_contract(self):
        docs = load_manual_annotations()
        jds = [d for d in docs if d.doc_type == "jd"][:2]
        report = evaluate_core_vs_preferred(self.matcher, jds, self.alias_map)
        self.assertGreater(report["on_gold_skills"]["support"], 0)
        self.assertGreaterEqual(report["on_gold_skills"]["accuracy"], 0.0)
        self.assertLessEqual(report["on_gold_skills"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
