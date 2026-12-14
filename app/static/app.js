(function () {
  "use strict";

  const SAVED_KEY = "healthtrack_saved_assessments";
  const LATEST_KEY = "healthtrack_latest_result";
  const EMPTY_ERROR = "Please enter at least one symptom";
  const FALLBACK_ERROR = "Unable to predict conditions at this time";

  const form = document.getElementById("symptom-form");
  const symptomsInput = document.getElementById("symptoms-input");
  const symptomSearch = document.getElementById("symptom-search");
  const chipsContainer = document.getElementById("symptom-chips");
  const selectedCountEl = document.getElementById("selected-count");
  const durationSelect = document.getElementById("duration-select");
  const severitySelect = document.getElementById("severity-select");
  const submitBtn = document.getElementById("submit-btn");
  const clearBtn = document.getElementById("clear-btn");
  const formError = document.getElementById("form-error");
  const savedNavCount = document.getElementById("saved-nav-count");

  let catalog = [];
  const selectedSymptoms = new Set();

  function updateSavedBadge() {
    try {
      const saved = JSON.parse(localStorage.getItem(SAVED_KEY) || "[]");
      if (Array.isArray(saved) && saved.length > 0) {
        savedNavCount.textContent = String(saved.length);
        savedNavCount.classList.remove("hidden");
      } else {
        savedNavCount.classList.add("hidden");
      }
    } catch (_) {
      savedNavCount.classList.add("hidden");
    }
  }

  function showError(message) {
    formError.textContent = message;
    formError.classList.remove("hidden");
  }

  function clearError() {
    formError.textContent = "";
    formError.classList.add("hidden");
  }

  function updateSelectedCount() {
    selectedCountEl.textContent = String(selectedSymptoms.size);
  }

  function renderChips(filterQuery) {
    const query = (filterQuery || "").trim().toLowerCase();
    chipsContainer.innerHTML = "";

    const filtered = catalog.filter((item) =>
      item.label.toLowerCase().includes(query) || item.key.toLowerCase().includes(query)
    );

    if (filtered.length === 0) {
      const empty = document.createElement("span");
      empty.className = "form-hint";
      empty.textContent = "No matching symptom tags found.";
      chipsContainer.appendChild(empty);
      return;
    }

    filtered.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "symptom-chip" + (selectedSymptoms.has(item.key) ? " selected" : "");
      btn.textContent = item.label;
      btn.setAttribute("aria-pressed", String(selectedSymptoms.has(item.key)));
      btn.addEventListener("click", () => {
        if (selectedSymptoms.has(item.key)) {
          selectedSymptoms.delete(item.key);
        } else {
          selectedSymptoms.add(item.key);
        }
        clearError();
        updateSelectedCount();
        renderChips(symptomSearch.value);
      });
      chipsContainer.appendChild(btn);
    });
  }

  async function loadCatalog() {
    try {
      const res = await fetch("/api/symptoms");
      if (!res.ok) return;
      catalog = await res.json();
      renderChips("");
    } catch (_) {
      // Non-blocking: free-text entry still works if catalog fails.
    }
  }

  async function loadHealthStats() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      document.getElementById("stat-model").textContent = data.model_name || "Unavailable";
      const metrics = data.metrics || {};
      if (metrics.num_conditions) {
        document.getElementById("stat-conditions").textContent = String(metrics.num_conditions);
      }
      if (metrics.num_features) {
        document.getElementById("stat-features").textContent = String(metrics.num_features);
      }
      const comparison = metrics.candidate_comparison || {};
      const selectedMetrics = comparison[data.model_name];
      if (selectedMetrics) {
        document.getElementById("stat-top3").textContent =
          (selectedMetrics.test_top3_accuracy * 100).toFixed(1) + "%";
        document.getElementById("stat-acc").textContent =
          (selectedMetrics.test_accuracy * 100).toFixed(1) + "%";
      }
    } catch (_) {
      document.getElementById("stat-model").textContent = "Unavailable";
    }
  }

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      symptomsInput.value = btn.getAttribute("data-preset") || "";
      clearError();
      symptomsInput.focus();
    });
  });

  symptomSearch.addEventListener("input", () => {
    renderChips(symptomSearch.value);
  });

  symptomsInput.addEventListener("input", clearError);

  clearBtn.addEventListener("click", () => {
    symptomsInput.value = "";
    symptomSearch.value = "";
    durationSelect.value = "";
    severitySelect.value = "";
    selectedSymptoms.clear();
    updateSelectedCount();
    clearError();
    renderChips("");
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();

    const text = symptomsInput.value.trim();
    const chosen = Array.from(selectedSymptoms);

    if (!text && chosen.length === 0) {
      showError(EMPTY_ERROR);
      return;
    }

    submitBtn.disabled = true;
    submitBtn.textContent = "Analyzing...";

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symptoms_text: text,
          selected_symptoms: chosen,
          duration: durationSelect.value || null,
          severity: severitySelect.value || null,
        }),
      });

      const payload = await response.json().catch(() => ({}));

      if (!response.ok) {
        showError(payload.detail || FALLBACK_ERROR);
        return;
      }

      if (!Array.isArray(payload.predictions) || payload.predictions.length === 0) {
        showError(FALLBACK_ERROR);
        return;
      }

      sessionStorage.setItem(LATEST_KEY, JSON.stringify(payload));
      window.location.href = "/results";
    } catch (_) {
      showError(FALLBACK_ERROR);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Analyze Symptoms";
    }
  });

  updateSavedBadge();
  loadCatalog();
  loadHealthStats();
})();
