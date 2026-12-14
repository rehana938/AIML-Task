(function () {
  "use strict";

  const SAVED_KEY = "healthtrack_saved_assessments";
  const LATEST_KEY = "healthtrack_latest_result";

  const noActiveSection = document.getElementById("no-active-result");
  const activeSection = document.getElementById("active-results-section");
  const saveBanner = document.getElementById("save-banner");
  const modelNameEl = document.getElementById("result-model-name");
  const contextMetaEl = document.getElementById("result-context-meta");
  const recognizedPillsEl = document.getElementById("recognized-pills");
  const unrecognizedNoteEl = document.getElementById("unrecognized-note");
  const predictionListEl = document.getElementById("prediction-list");
  const saveResultBtn = document.getElementById("save-result-btn");
  const downloadTxtBtn = document.getElementById("download-txt-btn");
  const downloadJsonBtn = document.getElementById("download-json-btn");
  const savedListEl = document.getElementById("saved-list");
  const clearSavedBtn = document.getElementById("clear-saved-btn");
  const savedNavCount = document.getElementById("saved-nav-count");

  let activeAssessment = null;

  function readSavedAssessments() {
    try {
      const parsed = JSON.parse(localStorage.getItem(SAVED_KEY) || "[]");
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function writeSavedAssessments(items) {
    localStorage.setItem(SAVED_KEY, JSON.stringify(items));
    updateSavedBadge(items.length);
  }

  function updateSavedBadge(count) {
    if (count > 0) {
      savedNavCount.textContent = String(count);
      savedNavCount.classList.remove("hidden");
    } else {
      savedNavCount.classList.add("hidden");
    }
  }

  function showSaveBanner(message) {
    saveBanner.textContent = message;
    saveBanner.classList.remove("hidden");
  }

  function urgencyClass(urgency) {
    const val = (urgency || "").toLowerCase();
    if (val.includes("seek") || val.includes("high")) return "urgency-high";
    if (val.includes("moderate")) return "urgency-moderate";
    return "urgency-low";
  }

  function renderActiveAssessment(data) {
    activeAssessment = data;
    if (!data || !Array.isArray(data.predictions) || data.predictions.length === 0) {
      activeSection.classList.add("hidden");
      noActiveSection.classList.remove("hidden");
      return;
    }

    noActiveSection.classList.add("hidden");
    activeSection.classList.remove("hidden");

    modelNameEl.textContent = data.model_name || "ML Classifier";

    const contextParts = [];
    if (data.duration) contextParts.push("Duration: " + data.duration);
    if (data.severity) contextParts.push("Severity: " + data.severity);
    if (data.timestamp_utc) {
      const formatted = new Date(data.timestamp_utc).toLocaleString();
      contextParts.push("Assessed: " + formatted);
    }
    contextMetaEl.textContent = contextParts.length > 0 ? " · " + contextParts.join(" · ") : "";

    recognizedPillsEl.innerHTML = "";
    (data.recognized_symptoms || []).forEach((sym) => {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = sym.label || sym.key;
      recognizedPillsEl.appendChild(pill);
    });

    if (Array.isArray(data.unrecognized_terms) && data.unrecognized_terms.length > 0) {
      unrecognizedNoteEl.textContent =
        "Note: Unrecognized phrases ignored during scoring: " + data.unrecognized_terms.join(", ");
      unrecognizedNoteEl.classList.remove("hidden");
    } else {
      unrecognizedNoteEl.classList.add("hidden");
    }

    predictionListEl.innerHTML = "";
    data.predictions.forEach((item, index) => {
      const card = document.createElement("article");
      card.className = "prediction-card" + (index === 0 ? " top-rank" : "");

      const topRow = document.createElement("div");
      topRow.className = "prediction-top";

      const left = document.createElement("div");
      const rank = document.createElement("div");
      rank.className = "rank-badge";
      rank.textContent = "Rank #" + (index + 1);

      const title = document.createElement("h2");
      title.className = "condition-name";
      title.textContent = item.condition;

      const badges = document.createElement("div");
      badges.className = "meta-badges";

      const catPill = document.createElement("span");
      catPill.className = "pill pill-neutral";
      catPill.textContent = item.category;

      const urgPill = document.createElement("span");
      urgPill.className = "urgency-pill " + urgencyClass(item.urgency);
      urgPill.textContent = "Urgency: " + item.urgency;

      badges.appendChild(catPill);
      badges.appendChild(urgPill);
      left.appendChild(rank);
      left.appendChild(title);
      left.appendChild(badges);

      const right = document.createElement("div");
      right.className = "confidence-block";

      const confVal = document.createElement("div");
      confVal.className = "confidence-value";
      confVal.textContent = Number(item.confidence).toFixed(1) + "%";

      const confLbl = document.createElement("div");
      confLbl.className = "confidence-label";
      confLbl.textContent = "Confidence score";

      right.appendChild(confVal);
      right.appendChild(confLbl);

      topRow.appendChild(left);
      topRow.appendChild(right);
      card.appendChild(topRow);

      const track = document.createElement("div");
      track.className = "progress-track";
      const fill = document.createElement("div");
      fill.className = "progress-fill";
      fill.style.width = Math.max(4, Math.min(100, Number(item.confidence))) + "%";
      track.appendChild(fill);
      card.appendChild(track);

      const summary = document.createElement("p");
      summary.className = "prediction-summary";
      summary.textContent = item.summary;
      card.appendChild(summary);

      const nextSteps = document.createElement("p");
      nextSteps.className = "prediction-next";
      const strongNext = document.createElement("strong");
      strongNext.textContent = "Suggested next steps: ";
      nextSteps.appendChild(strongNext);
      nextSteps.appendChild(document.createTextNode(item.next_steps));
      card.appendChild(nextSteps);

      if (Array.isArray(item.matched_symptoms) && item.matched_symptoms.length > 0) {
        const matchedRow = document.createElement("div");
        matchedRow.className = "pill-list";
        matchedRow.style.marginTop = "12px";

        const label = document.createElement("span");
        label.className = "form-hint";
        label.style.margin = "0 4px 0 0";
        label.textContent = "Matched symptoms:";
        matchedRow.appendChild(label);

        item.matched_symptoms.forEach((m) => {
          const mp = document.createElement("span");
          mp.className = "pill";
          mp.textContent = m;
          matchedRow.appendChild(mp);
        });
        card.appendChild(matchedRow);
      }

      predictionListEl.appendChild(card);
    });

    const alreadySaved = readSavedAssessments().some(
      (entry) => entry.timestamp_utc === data.timestamp_utc
    );
    saveResultBtn.textContent = alreadySaved ? "Saved ✓" : "Save Results";
    saveResultBtn.disabled = alreadySaved;
  }

  function renderSavedList() {
    const saved = readSavedAssessments();
    updateSavedBadge(saved.length);
    savedListEl.innerHTML = "";

    if (saved.length === 0) {
      clearSavedBtn.classList.add("hidden");
      const empty = document.createElement("p");
      empty.className = "form-hint";
      empty.style.margin = "0";
      empty.textContent = "No saved assessments yet.";
      savedListEl.appendChild(empty);
      return;
    }

    clearSavedBtn.classList.remove("hidden");

    saved.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "saved-item";

      const info = document.createElement("div");
      const topCondition = item.predictions && item.predictions[0] ? item.predictions[0].condition : "Assessment";
      const topScore = item.predictions && item.predictions[0] ? Number(item.predictions[0].confidence).toFixed(1) + "%" : "";
      const symptomsStr = (item.recognized_symptoms || []).map((s) => s.label).join(", ");
      const dateStr = item.timestamp_utc ? new Date(item.timestamp_utc).toLocaleString() : "";

      const heading = document.createElement("strong");
      heading.textContent = topCondition + (topScore ? " (" + topScore + ")" : "");
      const meta = document.createElement("div");
      meta.className = "form-hint";
      meta.style.margin = "2px 0 0";
      meta.textContent = "Symptoms: " + symptomsStr + (dateStr ? " · " + dateStr : "");

      info.appendChild(heading);
      info.appendChild(meta);

      const actions = document.createElement("div");
      actions.className = "btn-row";

      const viewBtn = document.createElement("button");
      viewBtn.type = "button";
      viewBtn.className = "btn btn-secondary";
      viewBtn.style.padding = "6px 12px";
      viewBtn.style.fontSize = "0.84rem";
      viewBtn.textContent = "View";
      viewBtn.addEventListener("click", () => {
        sessionStorage.setItem(LATEST_KEY, JSON.stringify(item));
        renderActiveAssessment(item);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger-ghost";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => {
        const current = readSavedAssessments();
        current.splice(idx, 1);
        writeSavedAssessments(current);
        renderSavedList();
        if (activeAssessment) {
          renderActiveAssessment(activeAssessment);
        }
      });

      actions.appendChild(viewBtn);
      actions.appendChild(delBtn);

      row.appendChild(info);
      row.appendChild(actions);
      savedListEl.appendChild(row);
    });
  }

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function formatPlainTextReport(data) {
    const lines = [
      "HEALTHTRACK AI — SYMPTOM ASSESSMENT REPORT",
      "==========================================",
      "Timestamp (UTC): " + (data.timestamp_utc || ""),
      "Model: " + (data.model_name || ""),
      "Reported Symptoms: " + (data.recognized_symptoms || []).map((s) => s.label).join(", "),
    ];
    if (data.duration) lines.push("Duration: " + data.duration);
    if (data.severity) lines.push("Severity: " + data.severity);
    lines.push("", "PREDICTED POTENTIAL CONDITIONS:");

    (data.predictions || []).forEach((p, idx) => {
      lines.push(
        "",
        idx + 1 + ". " + p.condition + " — " + Number(p.confidence).toFixed(1) + "% confidence",
        "   Category: " + p.category + " | Urgency: " + p.urgency,
        "   Summary: " + p.summary,
        "   Next Steps: " + p.next_steps
      );
      if (p.matched_symptoms && p.matched_symptoms.length > 0) {
        lines.push("   Matched Symptoms: " + p.matched_symptoms.join(", "));
      }
    });

    lines.push("", "DISCLAIMER:", data.disclaimer || "");
    return lines.join("\n");
  }

  saveResultBtn.addEventListener("click", () => {
    if (!activeAssessment) return;
    const saved = readSavedAssessments();
    const exists = saved.some((e) => e.timestamp_utc === activeAssessment.timestamp_utc);
    if (!exists) {
      saved.unshift(activeAssessment);
      writeSavedAssessments(saved);
      renderSavedList();
    }
    saveResultBtn.textContent = "Saved ✓";
    saveResultBtn.disabled = true;
    showSaveBanner("Assessment saved to your browser's Saved Assessments list.");
  });

  downloadTxtBtn.addEventListener("click", () => {
    if (!activeAssessment) return;
    triggerDownload(
      "healthtrack-assessment.txt",
      formatPlainTextReport(activeAssessment),
      "text/plain;charset=utf-8"
    );
  });

  downloadJsonBtn.addEventListener("click", () => {
    if (!activeAssessment) return;
    triggerDownload(
      "healthtrack-assessment.json",
      JSON.stringify(activeAssessment, null, 2),
      "application/json;charset=utf-8"
    );
  });

  clearSavedBtn.addEventListener("click", () => {
    writeSavedAssessments([]);
    renderSavedList();
    if (activeAssessment) {
      renderActiveAssessment(activeAssessment);
    }
  });

  // Load active assessment from sessionStorage on initial render.
  try {
    const raw = sessionStorage.getItem(LATEST_KEY);
    if (raw) {
      renderActiveAssessment(JSON.parse(raw));
    } else {
      renderActiveAssessment(null);
    }
  } catch (_) {
    renderActiveAssessment(null);
  }
  renderSavedList();
})();
