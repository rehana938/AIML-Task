"""FastAPI entry point and routes for HealthTrack AI."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.schemas import (
    ErrorResponse,
    SymptomCatalogItem,
    SymptomPredictionRequest,
    SymptomPredictionResponse,
)
from ml.catalog import CANONICAL_SYMPTOMS, SYMPTOM_DISPLAY_NAMES
from ml.predictor import (
    UNABLE_TO_PREDICT_MESSAGE,
    PredictionUnavailableError,
    SymptomPredictor,
)
from ml.train import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH

logger = logging.getLogger("healthtrack_ai")

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

EMPTY_SYMPTOMS_MESSAGE = "Please enter at least one symptom"
HTTP_422_STATUS = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)
MEDICAL_DISCLAIMER = (
    "HealthTrack AI provides informational condition suggestions using a mock machine learning "
    "dataset. It is not a medical diagnosis. Always consult a qualified healthcare professional "
    "for medical advice, diagnosis, or treatment."
)


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    predictor = SymptomPredictor(model_path=model_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            predictor.load()
            logger.info("Loaded ML model '%s' from %s", predictor.model_name, model_path)
        except PredictionUnavailableError:
            logger.warning(
                "ML model could not be loaded at startup; predictions will return fallback error."
            )
        application.state.predictor = predictor
        application.state.metrics_path = metrics_path
        yield

    application = FastAPI(
        title="HealthTrack AI",
        description="Symptom-to-condition suggestion web application powered by scikit-learn.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.predictor = predictor
    application.state.metrics_path = metrics_path

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index_page(request: Request) -> HTMLResponse:
        """Render the primary symptom input form page."""
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"disclaimer": MEDICAL_DISCLAIMER},
        )

    @application.get("/results", response_class=HTMLResponse, include_in_schema=False)
    async def results_page(request: Request) -> HTMLResponse:
        """Render the predicted conditions results display page."""
        return templates.TemplateResponse(
            request=request,
            name="results.html",
            context={"disclaimer": MEDICAL_DISCLAIMER},
        )

    @application.get("/api/health")
    async def health_check(request: Request) -> Dict[str, Any]:
        """Return application health, model readiness, and training evaluation summary."""
        active_predictor: SymptomPredictor = request.app.state.predictor
        metrics_summary: Dict[str, Any] = {}
        active_metrics_path: Path = request.app.state.metrics_path

        if active_metrics_path.exists():
            try:
                metrics_summary = json.loads(active_metrics_path.read_text(encoding="utf-8"))
            except Exception:
                metrics_summary = {}

        return {
            "status": "ok" if active_predictor.is_loaded else "degraded",
            "model_loaded": active_predictor.is_loaded,
            "model_name": active_predictor.model_name,
            "metrics": metrics_summary,
        }

    @application.get("/api/symptoms", response_model=List[SymptomCatalogItem])
    async def list_symptoms() -> List[SymptomCatalogItem]:
        """Return the sorted catalog of supported symptoms for the interactive UI."""
        return [
            SymptomCatalogItem(key=key, label=SYMPTOM_DISPLAY_NAMES[key])
            for key in sorted(CANONICAL_SYMPTOMS, key=lambda k: SYMPTOM_DISPLAY_NAMES[k])
        ]

    @application.post(
        "/api/predict",
        response_model=SymptomPredictionResponse,
        responses={
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def predict_conditions(
        payload: SymptomPredictionRequest,
        request: Request,
    ) -> SymptomPredictionResponse:
        """Validate symptoms and return at least three potential health conditions with scores."""
        cleaned_text = payload.symptoms_text.strip()
        cleaned_selected = [s.strip() for s in payload.selected_symptoms if s and s.strip()]

        if not cleaned_text and not cleaned_selected:
            raise HTTPException(
                status_code=HTTP_422_STATUS,
                detail=EMPTY_SYMPTOMS_MESSAGE,
            )

        active_predictor: SymptomPredictor = request.app.state.predictor
        try:
            result = active_predictor.predict(
                symptoms_text=cleaned_text,
                selected_symptoms=cleaned_selected,
                top_k=5,
            )
        except PredictionUnavailableError as exc:
            error_status = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if not active_predictor.is_loaded
                else HTTP_422_STATUS
            )
            raise HTTPException(
                status_code=error_status,
                detail=UNABLE_TO_PREDICT_MESSAGE,
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during prediction")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=UNABLE_TO_PREDICT_MESSAGE,
            ) from exc

        return SymptomPredictionResponse(
            predictions=result["predictions"],
            recognized_symptoms=result["recognized_symptoms"],
            unrecognized_terms=result["unrecognized_terms"],
            model_name=result["model_name"],
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            duration=payload.duration.strip() if payload.duration else None,
            severity=payload.severity.strip() if payload.severity else None,
            disclaimer=MEDICAL_DISCLAIMER,
        )

    return application


app = create_app()
