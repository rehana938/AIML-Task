"""Runtime inference service for predicting health conditions from parsed symptoms."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import pandas as pd

from ml.catalog import CONDITION_BY_NAME, SYMPTOM_DISPLAY_NAMES
from ml.symptom_parser import ParsedSymptoms, parse_symptoms
from ml.train import DEFAULT_MODEL_PATH

UNABLE_TO_PREDICT_MESSAGE = "Unable to predict conditions at this time"


class PredictionUnavailableError(RuntimeError):
    """Raised when the ML model is unavailable or cannot produce reliable predictions."""


@dataclass(frozen=True)
class ConditionPrediction:
    """Single predicted condition enriched with clinical guidance and matched symptoms."""

    condition: str
    confidence: float
    category: str
    urgency: str
    summary: str
    next_steps: str
    matched_symptoms: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition": self.condition,
            "confidence": self.confidence,
            "category": self.category,
            "urgency": self.urgency,
            "summary": self.summary,
            "next_steps": self.next_steps,
            "matched_symptoms": self.matched_symptoms,
        }


class SymptomPredictor:
    """Loads the trained scikit-learn model bundle and serves top-k condition predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        min_top_probability: float = 0.06,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_top_probability = min_top_probability
        self._bundle: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        """Load the serialized model bundle from disk."""
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
            bundle = joblib.load(self.model_path)
            if not isinstance(bundle, dict) or "model" not in bundle or "feature_names" not in bundle:
                raise ValueError("Invalid model bundle format.")
            self._bundle = bundle
        except Exception as exc:
            self._bundle = None
            raise PredictionUnavailableError(UNABLE_TO_PREDICT_MESSAGE) from exc

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def model_name(self) -> str:
        if self._bundle is None:
            return "Unavailable"
        return str(self._bundle.get("model_name", "Unknown"))

    def predict(
        self,
        symptoms_text: str | None = None,
        selected_symptoms: Sequence[str] | None = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Predict potential health conditions for the given symptoms.

        Raises:
            PredictionUnavailableError: If the model is unloaded/corrupted, no symptoms
                can be recognized, or model probabilities cannot be computed.
        """
        if self._bundle is None:
            self.load()

        assert self._bundle is not None
        parsed: ParsedSymptoms = parse_symptoms(
            symptoms_text=symptoms_text,
            selected_symptoms=selected_symptoms,
        )

        if not parsed.has_recognized_symptoms:
            raise PredictionUnavailableError(UNABLE_TO_PREDICT_MESSAGE)

        feature_names: List[str] = list(self._bundle["feature_names"])
        model = self._bundle["model"]

        # Build a single-row feature vector aligned strictly with training column order.
        row = {name: 1.0 if name in parsed.canonical_symptoms else 0.0 for name in feature_names}
        feature_frame = pd.DataFrame([row], columns=feature_names)

        try:
            probabilities = model.predict_proba(feature_frame)[0]
            classes = list(model.classes_)
        except Exception as exc:
            raise PredictionUnavailableError(UNABLE_TO_PREDICT_MESSAGE) from exc

        if len(probabilities) < 3 or float(max(probabilities)) < self.min_top_probability:
            raise PredictionUnavailableError(UNABLE_TO_PREDICT_MESSAGE)

        effective_k = max(3, min(top_k, len(classes)))
        ranked = sorted(
            zip(classes, probabilities),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )[:effective_k]

        predictions: List[Dict[str, Any]] = []
        for condition_name, prob in ranked:
            profile = CONDITION_BY_NAME.get(str(condition_name))
            known_condition_symptoms = (
                set(profile.primary_symptoms.keys()) | set(profile.secondary_symptoms.keys())
                if profile
                else set()
            )
            matched = [
                SYMPTOM_DISPLAY_NAMES.get(sym, sym.replace("_", " ").title())
                for sym in parsed.canonical_symptoms
                if sym in known_condition_symptoms
            ]

            predictions.append(
                ConditionPrediction(
                    condition=str(condition_name),
                    confidence=round(float(prob) * 100.0, 1),
                    category=profile.category if profile else "General",
                    urgency=profile.urgency if profile else "Moderate",
                    summary=profile.summary
                    if profile
                    else "Potential health condition matching reported symptoms.",
                    next_steps=profile.next_steps
                    if profile
                    else "Consult a qualified healthcare provider for clinical evaluation.",
                    matched_symptoms=matched,
                ).to_dict()
            )

        return {
            "recognized_symptoms": [
                {
                    "key": sym,
                    "label": SYMPTOM_DISPLAY_NAMES.get(sym, sym.replace("_", " ").title()),
                }
                for sym in parsed.canonical_symptoms
            ],
            "unrecognized_terms": parsed.unrecognized_terms,
            "model_name": self.model_name,
            "predictions": predictions,
        }
