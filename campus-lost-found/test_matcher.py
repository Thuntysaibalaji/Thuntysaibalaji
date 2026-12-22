"""Tests for retrieval ordering, explanations, and empty-query behavior."""
import unittest
from matcher import Matcher
from evaluate import evaluate


class MatcherTests(unittest.TestCase):
    def test_distinctive_description(self):
        for method in ("keyword", "tfidf"):
            with self.subTest(method=method):
                results = Matcher(method).search("black umbrella with a red strap")
                self.assertEqual(results[0]["id"], "f02")
                self.assertIn("red", results[0]["terms"])

    def test_empty_and_unknown_queries(self):
        for method in ("keyword", "tfidf"):
            self.assertEqual(Matcher(method).search(""), [])
            self.assertEqual(Matcher(method).search("xylophone"), [])

    def test_ranked_and_limited_results(self):
        results = Matcher().search("umbrella black", limit=2)
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])
        self.assertTrue(all(result["terms"] for result in results))

    def test_evaluation_baselines(self):
        for method in ("keyword", "tfidf"):
            self.assertEqual(evaluate(method), (12, 12))


if __name__ == "__main__":
    unittest.main()
