"""Pydantic request and response schemas for the HealthTrack AI API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class SymptomPredictionRequest(BaseModel):
    """Input payload for symptom analysis."""

    symptoms_text: str = Field(
        default="",
        max_length=1000,
        description="Comma-separated or natural-language symptoms entered by the patient.",
    )
    selected_symptoms: List[str] = Field(
        default_factory=list,
        max_length=30,
        description="List of canonical symptom keys selected from the symptom picker.",
    )
    duration: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional symptom duration context (e.g. '1-3 days').",
    )
    severity: Optional[str] = Field(
        default=None,
        max_length=32,
        description="Optional self-reported severity ('Mild', 'Moderate', 'Severe').",
    )


class RecognizedSymptom(BaseModel):
    """Normalized symptom key and human-readable label."""

    key: str
    label: str


class ConditionPredictionItem(BaseModel):
    """Predicted health condition with confidence percentage and guidance."""

    condition: str
    confidence: float = Field(..., ge=0.0, le=100.0)
    category: str
    urgency: str
    summary: str
    next_steps: str
    matched_symptoms: List[str]


class SymptomPredictionResponse(BaseModel):
    """Structured prediction response returned by /api/predict."""

    predictions: List[ConditionPredictionItem]
    recognized_symptoms: List[RecognizedSymptom]
    unrecognized_terms: List[str]
    model_name: str
    timestamp_utc: str
    duration: Optional[str] = None
    severity: Optional[str] = None
    disclaimer: str


class SymptomCatalogItem(BaseModel):
    """Single symptom option exposed to the UI symptom selector."""

    key: str
    label: str


class ErrorResponse(BaseModel):
    """Standard error payload."""

    detail: str
