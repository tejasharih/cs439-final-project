from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from final_project.compression import compress_head, compress_tail
from final_project.data import make_dataset
from final_project.experiment import run_experiment


class TestPipeline(unittest.TestCase):
    def test_dataset_size_matches_expected_shape(self) -> None:
        docs, labels = make_dataset(seed=42, samples_per_class=10)
        self.assertEqual(len(docs), 40)
        self.assertEqual(len(labels), 40)
        self.assertEqual(len(set(labels)), 4)

    def test_basic_compressors_respect_budget(self) -> None:
        text = "one two three four five six seven eight nine ten"
        self.assertEqual(compress_head(text, budget=4), "one two three four")
        self.assertEqual(compress_tail(text, budget=3), "eight nine ten")

    def test_experiment_generates_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = run_experiment(Path(tmp))
            self.assertIn("main_results", outputs)
            self.assertEqual(len(outputs["main_results"]), 4)
            keyword_row = outputs["main_results"][outputs["main_results"]["variant"] == "Keyword-12"].iloc[0]
            self.assertGreaterEqual(float(keyword_row["accuracy"]), 0.95)
            self.assertTrue((Path(tmp) / "token_results.csv").exists())
            self.assertTrue((Path(tmp) / "token_budget_curve.png").exists())


if __name__ == "__main__":
    unittest.main()
