"""Synthetic mock dataset generator for HealthTrack AI symptom-to-condition modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ml.catalog import CANONICAL_SYMPTOMS, CONDITION_PROFILES

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "symptoms_dataset.csv"


def generate_mock_dataset(
    samples_per_condition: int = 60,
    noise_rate: float = 0.015,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible binary symptom-to-condition mock dataset.

    Each row represents a synthetic patient presentation with binary indicators (0/1)
    across the canonical symptom vocabulary and a target `condition` label.
    Primary symptoms appear with high probability, secondary symptoms with moderate
    probability, and unrelated symptoms with a small background noise probability.
    """
    rng = np.random.default_rng(random_seed)
    rows: List[Dict[str, object]] = []

    for profile in CONDITION_PROFILES:
        for _ in range(samples_per_condition):
            row: Dict[str, object] = {}
            active_count = 0

            for symptom in CANONICAL_SYMPTOMS:
                if symptom in profile.primary_symptoms:
                    prob = profile.primary_symptoms[symptom]
                elif symptom in profile.secondary_symptoms:
                    prob = profile.secondary_symptoms[symptom]
                else:
                    prob = noise_rate

                present = int(rng.random() < prob)
                row[symptom] = present
                active_count += present

            # Guarantee at least two primary symptoms so every synthetic patient row is meaningful.
            if active_count == 0:
                fallback_symptoms = list(profile.primary_symptoms.keys())[:2]
                for symptom in fallback_symptoms:
                    row[symptom] = 1

            row["condition"] = profile.name
            rows.append(row)

    df = pd.DataFrame(rows, columns=[*CANONICAL_SYMPTOMS, "condition"])
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    return df


def save_mock_dataset(output_path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Generate and persist the mock dataset CSV to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_mock_dataset()
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    saved_path = save_mock_dataset()
    dataset = pd.read_csv(saved_path)
    print(
        f"Generated mock dataset at {saved_path} with {len(dataset)} rows "
        f"and {dataset['condition'].nunique()} conditions."
    )
