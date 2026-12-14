# HealthTrack AI

HealthTrack AI is a patient pre-visit symptom triage web application built with **FastAPI**, **scikit-learn**, and vanilla **HTML/CSS/JavaScript**. Patients can enter their symptoms in plain text or pick from a searchable symptom list to view ranked potential health conditions with confidence scores, suggested next steps, and options to save or export their results before visiting a healthcare provider.

> **Medical Disclaimer:** HealthTrack AI is built for educational and informational demonstration using a synthetic mock dataset. It is **not** a medical diagnostic tool. Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

---

## Key Features & Requirement Coverage

- **Symptom Input Form (`/`):** Supports both comma-separated/natural-language text (with everyday synonym matching) and interactive symptom selection chips, plus optional duration and severity context.
- **Empty-Input Validation:** Submitting without any symptoms displays the exact validation error:
  `Please enter at least one symptom`
- **ML Condition Prediction (`POST /api/predict`):** Uses a `scikit-learn` multi-class classifier trained on a reproducible mock dataset (`data/symptoms_dataset.csv`) to rank potential health conditions with calibrated confidence percentages.
- **Results Display & Save Options (`/results`):** Displays the top 5 predicted conditions (always at least 3) with confidence bars, urgency indicators, matched symptoms, clinical summaries, and options to **Save Results** locally in the browser or download a **`.txt` report** / **`.json` export**.
- **Graceful Prediction Error Handling:** When no symptoms can be recognized or the model artifact is unavailable/corrupted, the app gracefully displays:
  `Unable to predict conditions at this time`

---

## Project Structure

```text
healthtrack-ai/
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI routes, security headers, error handling
│   ├── schemas.py             # Pydantic request/response models & validation
│   ├── static/
│   │   ├── app.js             # Symptom input form logic & client validation
│   │   ├── results.js         # Results rendering, localStorage save, TXT/JSON export
│   │   └── styles.css         # Responsive UI styling
│   └── templates/
│       ├── index.html         # Symptom input page
│       └── results.html       # Results & saved assessments page
├── artifacts/
│   ├── model_metrics.json     # 5-fold CV and hold-out evaluation benchmark
│   └── model_pipeline.joblib  # Serialized trained model bundle
├── data/
│   └── symptoms_dataset.csv   # Generated mock dataset (1,080 rows, 18 conditions)
├── ml/
│   ├── __init__.py
│   ├── catalog.py             # 45 canonical symptoms, synonyms, 18 condition profiles
│   ├── dataset.py             # Deterministic synthetic dataset generator (seed=42)
│   ├── predictor.py           # Runtime inference & fallback error handling
│   ├── symptom_parser.py      # Input sanitization & synonym/phrase resolution
│   └── train.py               # Model training, CV evaluation, and artifact export
├── tests/
│   ├── __init__.py
│   ├── test_api.py            # Async HTTP route, validation, and error-handling tests
│   └── test_ml_pipeline.py    # Dataset, parser, and predictor unit tests
├── .gitignore
├── requirements.txt
└── README.md
```

---

## How to Run the Application

### 1. Prerequisites
- Python 3.10+

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Regenerate Mock Dataset & Retrain Model
Pre-generated data and model artifacts are already included in `data/` and `artifacts/`. To regenerate and retrain from scratch:
```bash
python -m ml.dataset
python -m ml.train
```

### 4. Start the Web Server
```bash
uvicorn app.main:app --reload
```
Open your browser and visit:
- Symptom Checker: `http://127.0.0.1:8000/`
- Results & Saved Assessments: `http://127.0.0.1:8000/results`
- Interactive API Docs (Swagger): `http://127.0.0.1:8000/docs`

### 5. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

---

## Machine Learning Approach & Evaluation

### Mock Dataset (`ml/dataset.py`)
- **Size:** 1,080 synthetic patient records (`60` samples per condition across `18` common outpatient conditions).
- **Features:** `45` binary symptom indicators (`0`/`1`) covering respiratory, neurological, gastrointestinal, urological, dermatological, and systemic presentations.
- **Realism:** Each condition defines primary symptom probabilities (`0.55–0.96`), secondary symptom probabilities (`0.20–0.65`), and a `1.5%` background noise rate with a fixed random seed (`42`) for full reproducibility.

### Input Normalization (`ml/symptom_parser.py`)
Patients often type everyday phrases rather than clinical keys. The parser cleans punctuation, splits multi-symptom input, and maps synonyms (e.g., `"high temperature"` → `fever`, `"stuffy nose"` → `nasal_congestion`, `"throwing up"` → `vomiting`) into canonical symptom features before vectorization. If zero known symptoms are matched, inference is halted safely and `'Unable to predict conditions at this time'` is returned rather than guessing blindly.

### Model Training & Comparison (`ml/train.py`)
Using an 80/20 stratified train/test split (`864` train / `216` test rows) and 5-fold stratified cross-validation on the training split, three candidate models were benchmarked:

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro-F1 | Hold-out Accuracy | Hold-out Macro-F1 | Hold-out Top-3 Accuracy |
| --- | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** *(Selected)* | **96.07%** | **96.05%** | **94.44%** | **94.43%** | **99.54%** |
| RandomForest | 93.63% | 93.50% | 92.13% | 91.88% | 99.07% |
| ComplementNB | 86.92% | 84.96% | 89.81% | 88.63% | 98.15% |

### Key Design Decisions
1. **Why Logistic Regression:** Multinomial Logistic Regression achieved the highest CV score (`96.07%`), Macro-F1 (`94.43%`), and Top-3 accuracy (`99.54%`) while producing smooth, well-calibrated probability distributions ideal for ranking differential conditions.
2. **Prioritizing Top-3 Accuracy:** For patient pre-visit triage, surfacing the true condition within the top 3–5 suggestions is clinically more useful than optimizing top-1 accuracy alone.
3. **Explicit Unknown-Input Rejection:** Rather than passing an all-zero vector to `predict_proba()` (which would output arbitrary prior probabilities), the predictor explicitly rejects unrecognized inputs with `'Unable to predict conditions at this time'`.
4. **Client + Server Validation:** Empty-form checks run both in the browser for instant feedback and on the FastAPI backend (`POST /api/predict`) to guarantee consistency across direct API callers and UI users.
5. **Security & Privacy:** Input lengths are bounded by Pydantic schemas, all user text is rendered via `textContent` (preventing DOM XSS), standard security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`) are attached, and saved assessments stay local in the user's browser `localStorage`.

---

## Example Inputs & Outputs

### Example 1: Valid Symptom Submission (`POST /api/predict`)
**Request:**
```json
{
  "symptoms_text": "fever, chills, body aches, fatigue, dry cough",
  "selected_symptoms": [],
  "duration": "1-3 days",
  "severity": "Moderate"
}
```

**Response (`200 OK`, truncated for brevity):**
```json
{
  "predictions": [
    {
      "condition": "Influenza (Flu)",
      "confidence": 99.5,
      "category": "Respiratory Viral",
      "urgency": "Moderate",
      "matched_symptoms": ["Fever", "Chills", "Body Aches", "Fatigue", "Dry Cough"]
    },
    {
      "condition": "Streptococcal Pharyngitis (Strep Throat)",
      "confidence": 0.2,
      "category": "Bacterial Infection",
      "urgency": "Moderate",
      "matched_symptoms": ["Fever", "Chills", "Body Aches"]
    },
    {
      "condition": "Acute Bronchitis",
      "confidence": 0.1,
      "category": "Lower Respiratory",
      "urgency": "Moderate",
      "matched_symptoms": ["Fever", "Fatigue", "Body Aches"]
    }
  ],
  "model_name": "LogisticRegression"
}
```

### Example 2: Empty Submission (`POST /api/predict`)
**Request:** `{ "symptoms_text": "", "selected_symptoms": [] }`  
**Response (`422`):** `{ "detail": "Please enter at least one symptom" }`

### Example 3: Unrecognized Symptoms or Unavailable Model (`POST /api/predict`)
**Request:** `{ "symptoms_text": "qwertyuiop, asdfghjkl" }`  
**Response (`422` / `503`):** `{ "detail": "Unable to predict conditions at this time" }`

---

## AI Usage Disclosure

- **AI Tool Used:** Antigravity (Google DeepMind coding assistant, powered by Gemini).
- **Parts Touched:**
  - Designed and scaffolded the modular project layout (`app/`, `ml/`, `tests/`).
  - Generated the synthetic symptom catalog (`ml/catalog.py`) and probabilistic dataset generator (`ml/dataset.py`).
  - Implemented the scikit-learn training/comparison pipeline (`ml/train.py`), synonym parser (`ml/symptom_parser.py`), and predictor (`ml/predictor.py`).
  - Built the FastAPI backend (`app/main.py`, `app/schemas.py`) and responsive HTML/CSS/JS frontend (`app/templates/`, `app/static/`).
  - Drafted the `unittest` unit/API test suite (`tests/`) and this `README.md`.
- **What Was Verified and Changed Afterwards:**
  - Executed `python -m ml.dataset` and `python -m ml.train` to verify dataset balance (`1,080` rows, `18` conditions) and inspect real CV/hold-out metrics across all three candidate classifiers.
  - Executed all `15` automated tests (`python -m unittest discover -s tests -v`), switched API tests from deprecated `TestClient` blocking behavior to `httpx.AsyncClient` with `ASGITransport`, and updated FastAPI status codes to eliminate deprecation warnings.
  - Performed a live `uvicorn` HTTP server smoke test verifying `/api/health` and `/api/predict` responses and exact validation/fallback error strings.
