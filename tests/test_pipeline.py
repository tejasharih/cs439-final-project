from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from final_project.compression import compress_head, compress_tail
from final_project.data import make_dataset, make_noisy_dataset
from final_project.experiment import run_experiment


class TestPipeline(unittest.TestCase):
    def test_dataset_size_matches_expected_shape(self) -> None:
        docs, labels = make_dataset(seed=42, samples_per_class=10)
        self.assertEqual(len(docs), 40)
        self.assertEqual(len(labels), 40)
        self.assertEqual(len(set(labels)), 4)

    def test_noisy_dataset_is_also_balanced(self) -> None:
        docs, labels = make_noisy_dataset(seed=123, samples_per_class=12)
        self.assertEqual(len(docs), 48)
        self.assertEqual(len(labels), 48)
        self.assertEqual(len(set(labels)), 4)

    def test_basic_compressors_respect_budget(self) -> None:
        text = "one two three four five six seven eight nine ten"
        self.assertEqual(compress_head(text, budget=4), "one two three four")
        self.assertEqual(compress_tail(text, budget=3), "eight nine ten")

    def test_experiment_generates_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = run_experiment(Path(tmp))
            self.assertIn("main_results", outputs)
            self.assertEqual(len(outputs["main_results"]), 8)
            keyword_rows = outputs["main_results"][outputs["main_results"]["variant"] == "Keyword-12"]
            self.assertGreaterEqual(float(keyword_rows["accuracy"].min()), 0.9)
            self.assertTrue((Path(tmp) / "token_results.csv").exists())
            self.assertTrue((Path(tmp) / "token_budget_curve.png").exists())
            self.assertTrue((Path(tmp) / "late_signal_results.csv").exists())
            self.assertTrue((Path(tmp) / "noisy_mixed_results.csv").exists())


if __name__ == "__main__":
    unittest.main()
