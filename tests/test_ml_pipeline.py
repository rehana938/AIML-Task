"""Unit tests for dataset generation, symptom parsing, and ML prediction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.catalog import CANONICAL_SYMPTOMS, CONDITION_PROFILES
from ml.dataset import generate_mock_dataset
from ml.predictor import (
    UNABLE_TO_PREDICT_MESSAGE,
    PredictionUnavailableError,
    SymptomPredictor,
)
from ml.symptom_parser import parse_symptoms


class TestMockDataset(unittest.TestCase):
    """Verify mock dataset generation properties and reproducibility."""

    def test_dataset_shape_and_balance(self) -> None:
        df = generate_mock_dataset(samples_per_condition=20, random_seed=42)
        expected_rows = 20 * len(CONDITION_PROFILES)
        self.assertEqual(len(df), expected_rows)
        self.assertEqual(list(df.columns), [*CANONICAL_SYMPTOMS, "condition"])
        self.assertEqual(df["condition"].nunique(), len(CONDITION_PROFILES))

        # Every synthetic patient must present at least one symptom.
        symptom_sums = df[CANONICAL_SYMPTOMS].sum(axis=1)
        self.assertTrue((symptom_sums >= 1).all())

    def test_dataset_is_deterministic(self) -> None:
        df1 = generate_mock_dataset(samples_per_condition=10, random_seed=42)
        df2 = generate_mock_dataset(samples_per_condition=10, random_seed=42)
        self.assertTrue(df1.equals(df2))


class TestSymptomParser(unittest.TestCase):
    """Verify text cleaning, synonym mapping, and phrase extraction."""

    def test_parses_canonical_and_synonyms(self) -> None:
        parsed = parse_symptoms(
            symptoms_text="high temperature, stuffy nose, throwing up",
            selected_symptoms=["headache"],
        )
        self.assertTrue(parsed.has_any_input)
        self.assertTrue(parsed.has_recognized_symptoms)
        self.assertEqual(
            set(parsed.canonical_symptoms),
            {"headache", "fever", "nasal_congestion", "vomiting"},
        )
        self.assertEqual(parsed.unrecognized_terms, [])

    def test_handles_natural_phrase_and_unrecognized_terms(self) -> None:
        parsed = parse_symptoms("I have a sore throat, unknownxyz")
        self.assertIn("sore_throat", parsed.canonical_symptoms)
        self.assertIn("unknownxyz", parsed.unrecognized_terms)

    def test_empty_and_gibberish_inputs(self) -> None:
        empty_parsed = parse_symptoms("   ", [])
        self.assertFalse(empty_parsed.has_any_input)
        self.assertFalse(empty_parsed.has_recognized_symptoms)

        gibberish_parsed = parse_symptoms("zxqvbnm, plmoknijb")
        self.assertTrue(gibberish_parsed.has_any_input)
        self.assertFalse(gibberish_parsed.has_recognized_symptoms)


class TestSymptomPredictor(unittest.TestCase):
    """Verify ML inference outputs and failure handling."""

    def setUp(self) -> None:
        self.predictor = SymptomPredictor()
        self.predictor.load()

    def test_returns_at_least_three_ranked_predictions(self) -> None:
        result = self.predictor.predict("fever, chills, body aches, fatigue, dry cough")
        predictions = result["predictions"]
        self.assertGreaterEqual(len(predictions), 3)
        self.assertEqual(predictions[0]["condition"], "Influenza (Flu)")

        confidences = [p["confidence"] for p in predictions]
        self.assertEqual(confidences, sorted(confidences, reverse=True))
        for score in confidences:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 100.0)

    def test_raises_for_unrecognized_symptoms(self) -> None:
        with self.assertRaises(PredictionUnavailableError) as ctx:
            self.predictor.predict("purple banana spaceship")
        self.assertEqual(str(ctx.exception), UNABLE_TO_PREDICT_MESSAGE)

    def test_raises_when_model_artifact_missing_or_corrupt(self) -> None:
        missing_predictor = SymptomPredictor(model_path=Path("nonexistent/model.joblib"))
        with self.assertRaises(PredictionUnavailableError) as ctx:
            missing_predictor.load()
        self.assertEqual(str(ctx.exception), UNABLE_TO_PREDICT_MESSAGE)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_model.joblib"
            bad_path.write_text("not a valid joblib artifact", encoding="utf-8")
            bad_predictor = SymptomPredictor(model_path=bad_path)
            with self.assertRaises(PredictionUnavailableError) as bad_ctx:
                bad_predictor.load()
            self.assertEqual(str(bad_ctx.exception), UNABLE_TO_PREDICT_MESSAGE)


if __name__ == "__main__":
    unittest.main()
