"""Symptom parsing, normalization, and synonym resolution utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from ml.catalog import CANONICAL_SYMPTOMS, SYMPTOM_SYNONYMS

# Pre-build lookup tables sorted by phrase length (longest first) for clean phrase extraction.
_CANONICAL_PHRASES: List[Tuple[str, str]] = sorted(
    [(symptom.replace("_", " "), symptom) for symptom in CANONICAL_SYMPTOMS],
    key=lambda item: len(item[0]),
    reverse=True,
)
_SYNONYM_PHRASES: List[Tuple[str, str]] = sorted(
    list(SYMPTOM_SYNONYMS.items()),
    key=lambda item: len(item[0]),
    reverse=True,
)
_CANONICAL_SET = set(CANONICAL_SYMPTOMS)


@dataclass(frozen=True)
class ParsedSymptoms:
    """Result of parsing user-supplied symptom text or selected tags."""

    canonical_symptoms: List[str]
    unrecognized_terms: List[str]
    raw_terms: List[str]

    @property
    def has_any_input(self) -> bool:
        return len(self.raw_terms) > 0

    @property
    def has_recognized_symptoms(self) -> bool:
        return len(self.canonical_symptoms) > 0


def _clean_text(text: str) -> str:
    """Normalize punctuation, underscores, and whitespace while keeping letters/spaces."""
    cleaned = text.lower().strip()
    cleaned = cleaned.replace("_", " ").replace("-", " ")
    cleaned = re.sub(r"[^a-z0-9\s,;\n/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _split_candidate_terms(raw_text: str) -> List[str]:
    """Split user text on common delimiters (comma, semicolon, newline, slash, 'and')."""
    if not raw_text or not raw_text.strip():
        return []
    # Split on delimiters first, then also handle ' and ' inside phrases.
    chunks = re.split(r"[,;\n/|]+", raw_text)
    terms: List[str] = []
    for chunk in chunks:
        subchunks = re.split(r"\band\b", chunk, flags=re.IGNORECASE)
        for sub in subchunks:
            cleaned = _clean_text(sub)
            if cleaned:
                terms.append(cleaned)
    return terms


def _match_phrase_in_chunk(chunk: str) -> List[str]:
    """Extract one or more canonical symptoms embedded in a natural-language chunk."""
    matched: List[str] = []
    remaining = f" {chunk} "

    for phrase, canonical in _CANONICAL_PHRASES + _SYNONYM_PHRASES:
        pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
        if re.search(pattern, remaining):
            if canonical not in matched:
                matched.append(canonical)
            remaining = re.sub(pattern, " ", remaining)

    return matched


def parse_symptoms(
    symptoms_text: str | None = None,
    selected_symptoms: Sequence[str] | Iterable[str] | None = None,
) -> ParsedSymptoms:
    """Parse free-text and/or selected canonical symptom chips into canonical symptom keys.

    Args:
        symptoms_text: Free-form text entered by the user (e.g., "fever, cough, sore throat").
        selected_symptoms: Optional list of symptom keys/labels selected from UI chips.

    Returns:
        ParsedSymptoms containing deduplicated canonical symptoms and any unrecognized chunks.
    """
    raw_terms: List[str] = []
    canonical_symptoms: List[str] = []
    unrecognized_terms: List[str] = []

    def _add_canonical(sym: str) -> None:
        if sym in _CANONICAL_SET and sym not in canonical_symptoms:
            canonical_symptoms.append(sym)

    # 1. Process structured selections first.
    if selected_symptoms:
        for item in selected_symptoms:
            if not isinstance(item, str):
                continue
            normalized = item.strip().lower().replace(" ", "_").replace("-", "_")
            if not normalized:
                continue
            raw_terms.append(item.strip())
            if normalized in _CANONICAL_SET:
                _add_canonical(normalized)
            else:
                extracted = _match_phrase_in_chunk(_clean_text(item))
                if extracted:
                    for sym in extracted:
                        _add_canonical(sym)
                else:
                    unrecognized_terms.append(item.strip())

    # 2. Process free-text input.
    if symptoms_text and symptoms_text.strip():
        chunks = _split_candidate_terms(symptoms_text)
        for chunk in chunks:
            raw_terms.append(chunk)
            as_key = chunk.replace(" ", "_")
            if as_key in _CANONICAL_SET:
                _add_canonical(as_key)
                continue
            if chunk in SYMPTOM_SYNONYMS:
                _add_canonical(SYMPTOM_SYNONYMS[chunk])
                continue

            extracted = _match_phrase_in_chunk(chunk)
            if extracted:
                for sym in extracted:
                    _add_canonical(sym)
            else:
                unrecognized_terms.append(chunk)

    return ParsedSymptoms(
        canonical_symptoms=canonical_symptoms,
        unrecognized_terms=unrecognized_terms,
        raw_terms=raw_terms,
    )
