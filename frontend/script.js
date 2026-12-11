const state = {
  results: null,
  leaderboard: [],
  sortKey: "rank",
  sortAsc: true,
  selectedCompare: new Set(["chatgpt", "gemini", "claude"]),
  charts: {},
  pollTimer: null,
};

const PALETTE = ["#3b82f6", "#10b981", "#22d3ee", "#f59e0b", "#a855f7", "#ec4899"];

function statusClass(status) {
  return "status-" + String(status || "NOT_RUN").replace(/\s+/g, "_");
}

function fmtNum(val, digits = 4) {
  return val === null || val === undefined ? "—" : Number(val).toFixed(digits);
}

function fmtSec(val) {
  return val === null || val === undefined ? "—" : `${Number(val).toFixed(2)}s`;
}

function escapeHtml(value) {
  return String(value ?? "—").replace(/[&<>\"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
  }[char]));
}

function showBanner(msg, type = "info") {
  const el = document.getElementById("feedback-banner");
  el.textContent = msg;
  el.className = `feedback-banner ${type}`;
}

function hideBanner() {
  document.getElementById("feedback-banner").classList.add("hidden");
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

async function loadAllData() {
  try {
    const [statusData, resultsData, lbData] = await Promise.all([
      fetchJson("/api/status"),
      fetchJson("/api/results"),
      fetchJson("/api/leaderboard"),
    ]);

    state.results = resultsData;
    state.leaderboard = lbData.leaderboard || [];
    state.status = statusData;
    const jobJustFinished = !statusData.job?.is_running && Boolean(state.pollTimer);
    if (jobJustFinished) stopPolling();

    renderHeaderAndSummary(statusData);
    renderCompetitorCards(resultsData.competitors || {});
    renderLeaderboard();
    renderCharts(resultsData.competitors || {});
    renderCompareSection(resultsData.competitors || {});
    if (typeof Chart === "undefined") {
      showBanner("Chart.js could not load from its CDN (network unavailable); model results and controls are still available.", "info");
    } else if (jobJustFinished) {
      const err = statusData.job?.last_error;
      showBanner(err ? `Evaluation ended with an error: ${err}` : "Evaluation completed. Results and leaderboard updated.", err ? "error" : "success");
    }

    const isRunning = Boolean(statusData.job && statusData.job.is_running);
    setControlsRunning(isRunning, statusData.job?.current_model);

    if (isRunning && !state.pollTimer) {
      startPolling();
    }
    updateSubmissionOptions(resultsData.competitors || {});
  } catch (err) {
    showBanner(`Error loading Arena data: ${err.message}`, "error");
  }
}

function setControlsRunning(isRunning, currentModel) {
  document.getElementById("btn-run-all").disabled = isRunning;
  document.getElementById("btn-run-selected").disabled = isRunning;

  const badge = document.getElementById("hdr-comp-status");
  if (isRunning) {
    badge.textContent = currentModel ? `RUNNING (${currentModel})` : "RUNNING";
    badge.className = "meta-value status-pill status-RUNNING";
    showBanner(
      currentModel
        ? `Evaluating ${currentModel} with 5-fold cross-validation...`
        : "Evaluation job in progress...",
      "info"
    );
  } else {
    badge.textContent = "READY";
    badge.className = "meta-value status-pill status-SUCCESS";
  }
}

function startPolling() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(loadAllData, 2000);
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function renderHeaderAndSummary(status) {
  document.getElementById("hdr-dataset-status").textContent = status.dataset_ready
    ? `${status.train_rows} train / ${status.test_rows} test`
    : "Dataset Missing";
  document.getElementById("hdr-last-eval").textContent =
    status.last_evaluation_time || "Not run yet";

  document.getElementById("sum-total").textContent = status.total_competitors ?? 6;
  document.getElementById("sum-success").textContent = status.models_succeeded ?? 0;
  document.getElementById("sum-failed").textContent = status.models_failed ?? 0;
  document.getElementById("sum-best-rmse").textContent =
    status.best_rmse !== null && status.best_rmse !== undefined
      ? Number(status.best_rmse).toFixed(5)
      : "—";
  document.getElementById("sum-total-time").textContent = fmtSec(
    status.total_evaluation_time_sec
  );
}

function renderCompetitorCards(competitors) {
  const container = document.getElementById("competitor-cards");
  container.innerHTML = "";

  Object.values(competitors).forEach((comp) => {
    const meta = comp.metadata || {};
    const card = document.createElement("div");
    card.className = "comp-card";
    card.innerHTML = `
      <div class="comp-top">
        <div>
          <div class="comp-ai">${escapeHtml(comp.ai_name)}</div>
          <div class="comp-model-name">${escapeHtml(meta.model_name || "No model metadata")}</div>
        </div>
        <span class="status-pill ${statusClass(comp.status)}">${escapeHtml(comp.status)}</span>
      </div>
      <div class="comp-algo"><strong>Algorithm:</strong> ${escapeHtml(meta.algorithm || "—")}</div>
      <div class="comp-metrics">
        <div>
          <span class="comp-metric-label">Mean RMSE</span>
          <span class="comp-metric-val">${fmtNum(comp.mean_rmse, 5)}</span>
        </div>
        <div>
          <span class="comp-metric-label">Train Time</span>
          <span class="comp-metric-val">${fmtSec(comp.train_time_sec)}</span>
        </div>
        <div>
          <span class="comp-metric-label">Predict Time</span>
          <span class="comp-metric-val">${fmtSec(comp.predict_time_sec)}</span>
        </div>
      </div>
      ${comp.error ? `<div class="comp-error">${escapeHtml(comp.error)}</div>` : ""}
      <div class="comp-actions">
        <button class="btn btn-secondary btn-sm" data-run="${comp.ai_key}" ${
          comp.status === "NOT PROVIDED" ? "disabled" : ""
        }>Run</button>
        <button class="btn btn-ghost btn-sm" data-detail="${comp.ai_key}">Details</button>
      </div>
    `;
    container.appendChild(card);
  });

  container.querySelectorAll("[data-run]").forEach((btn) => {
    btn.addEventListener("click", () => runSingleModel(btn.dataset.run));
  });
  container.querySelectorAll("[data-detail]").forEach((btn) => {
    btn.addEventListener("click", () => openModelDetails(btn.dataset.detail));
  });
}

function renderLeaderboard() {
  const tbody = document.getElementById("leaderboard-body");
  tbody.innerHTML = "";

  const ranked = state.leaderboard.filter((r) => r.status === "SUCCESS" && r.rank !== null && r.rank !== undefined);
  const unranked = state.leaderboard.filter((r) => r.status !== "SUCCESS" || r.rank === null || r.rank === undefined);
  const rows = [...ranked, ...unranked];
  rows.sort((a, b) => {
    const aRanked = a.status === "SUCCESS" && a.rank !== null && a.rank !== undefined;
    const bRanked = b.status === "SUCCESS" && b.rank !== null && b.rank !== undefined;
    if (aRanked !== bRanked) return aRanked ? -1 : 1;
    if (!aRanked && !bRanked) return String(a.ai_name).localeCompare(String(b.ai_name));
    const k = state.sortKey;
    const va = a[k];
    const vb = b[k];
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === "number" && typeof vb === "number") {
      return state.sortAsc ? va - vb : vb - va;
    }
    return state.sortAsc
      ? String(va).localeCompare(String(vb))
      : String(vb).localeCompare(String(va));
  });

  rows.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${r.rank ?? "—"}</td>
      <td><strong>${escapeHtml(r.ai_name)}</strong></td>
      <td>${escapeHtml(r.model_name || "—")}</td>
      <td>${escapeHtml(r.algorithm || "—")}</td>
      <td><strong>${fmtNum(r.mean_rmse, 5)}</strong></td>
      <td>${fmtNum(r.std_rmse, 5)}</td>
      <td>${fmtSec(r.train_time_sec)}</td>
      <td><span class="status-pill ${statusClass(r.status)}">${escapeHtml(r.status)}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function upsertChart(id, config) {
  if (state.charts[id]) {
    state.charts[id].destroy();
  }
  const canvas = document.getElementById(id);
  if (typeof Chart === "undefined") {
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#93a4c3";
    ctx.font = "14px sans-serif";
    ctx.fillText("Chart.js unavailable — dashboard metrics remain available in the table.", 14, 30);
    return;
  }
  const ctx = canvas.getContext("2d");
  state.charts[id] = new Chart(ctx, config);
}

function renderCharts(competitors) {
  const succeeded = Object.values(competitors).filter(
    (c) => c.status === "SUCCESS" && c.mean_rmse !== null
  );
  const labels = succeeded.map((c) => c.ai_name);

  const commonOptions = {
    responsive: true,
    plugins: {
      legend: { labels: { color: "#e6edf7" } },
    },
    scales: {
      x: { ticks: { color: "#93a4c3" }, grid: { color: "rgba(255,255,255,0.06)" } },
      y: { ticks: { color: "#93a4c3" }, grid: { color: "rgba(255,255,255,0.06)" } },
    },
  };

  upsertChart("chart-rmse", {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Mean Log RMSE",
          data: succeeded.map((c) => c.mean_rmse),
          backgroundColor: PALETTE.slice(0, labels.length),
          borderRadius: 6,
        },
      ],
    },
    options: commonOptions,
  });

  upsertChart("chart-train-time", {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Training Time (s)",
          data: succeeded.map((c) => c.train_time_sec),
          backgroundColor: "#3b82f6",
          borderRadius: 6,
        },
      ],
    },
    options: commonOptions,
  });

  upsertChart("chart-pred-time", {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Prediction Time (s)",
          data: succeeded.map((c) => c.predict_time_sec),
          backgroundColor: "#22d3ee",
          borderRadius: 6,
        },
      ],
    },
    options: commonOptions,
  });

  upsertChart("chart-folds", {
    type: "line",
    data: {
      labels: ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"],
      datasets: succeeded.map((c, i) => ({
        label: c.ai_name,
        data: c.fold_rmses || [],
        borderColor: PALETTE[i % PALETTE.length],
        backgroundColor: PALETTE[i % PALETTE.length],
        tension: 0.25,
      })),
    },
    options: commonOptions,
  });

  upsertChart("chart-consistency", {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Mean RMSE",
          data: succeeded.map((c) => c.mean_rmse),
          backgroundColor: "#10b981",
          borderRadius: 6,
        },
        {
          label: "Std RMSE (Fold Variance)",
          data: succeeded.map((c) => c.std_rmse),
          backgroundColor: "#f59e0b",
          borderRadius: 6,
        },
      ],
    },
    options: commonOptions,
  });
}

function renderCompareSection(competitors) {
  const selector = document.getElementById("compare-selector");
  const container = document.getElementById("compare-container");
  selector.innerHTML = "";

  Object.values(competitors).forEach((c) => {
    const label = document.createElement("label");
    label.className = "compare-chip";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedCompare.has(c.ai_key);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedCompare.add(c.ai_key);
      else state.selectedCompare.delete(c.ai_key);
      renderCompareTable(competitors);
    });
    label.appendChild(cb);
    label.appendChild(document.createTextNode(c.ai_name));
    selector.appendChild(label);
  });

  renderCompareTable(competitors);
}

function renderCompareTable(competitors) {
  const container = document.getElementById("compare-container");
  const selected = Object.values(competitors).filter((c) =>
    state.selectedCompare.has(c.ai_key)
  );
  if (selected.length < 2) {
    container.innerHTML =
      '<div style="padding:14px;color:#93a4c3;">Select at least 2 competitors above to compare them side by side.</div>';
    return;
  }

  const rows = [
    ["Status", (c) => c.status],
    ["Model Name", (c) => c.metadata?.model_name || "—"],
    ["Algorithm", (c) => c.metadata?.algorithm || "—"],
    ["Mean RMSE", (c) => fmtNum(c.mean_rmse, 5)],
    ["Std RMSE", (c) => fmtNum(c.std_rmse, 5)],
    ["Fold Scores", (c) => (c.fold_rmses?.length ? c.fold_rmses.map((v) => v.toFixed(4)).join(", ") : "—")],
    ["Train Time", (c) => fmtSec(c.train_time_sec)],
    ["Predict Time", (c) => fmtSec(c.predict_time_sec)],
    ["Preprocessing", (c) => (c.metadata?.preprocessing?.length ? c.metadata.preprocessing.join("; ") : "—")],
    ["Feature Engineering", (c) => (c.metadata?.feature_engineering?.length ? c.metadata.feature_engineering.join("; ") : "—")],
    ["Description", (c) => c.metadata?.description || c.error || "—"],
  ];

  let html = "<table><thead><tr><th>Attribute</th>";
  selected.forEach((c) => {
    html += `<th>${escapeHtml(c.ai_name)}</th>`;
  });
  html += "</tr></thead><tbody>";

  rows.forEach(([label, getter]) => {
    html += `<tr><td><strong>${label}</strong></td>`;
    selected.forEach((c) => {
      html += `<td>${escapeHtml(getter(c))}</td>`;
    });
    html += "</tr>";
  });

  html += "</tbody></table>";
  container.innerHTML = html;
}

async function runAllModels() {
  try {
    await fetchJson("/api/run-all", { method: "POST" });
    setControlsRunning(true, null);
    startPolling();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

async function runSingleModel(aiKey) {
  try {
    await fetchJson(`/api/run/${aiKey}`, { method: "POST" });
    setControlsRunning(true, aiKey);
    startPolling();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

async function openModelDetails(aiKey) {
  try {
    const comp = await fetchJson(`/api/model/${aiKey}`);
    const meta = comp.metadata || {};
    document.getElementById("modal-title").textContent = `${comp.ai_name} — ${meta.model_name || comp.status}`;
    const prepList = (meta.preprocessing || []).map((x) => `<li>${x}</li>`).join("") || "<li>—</li>";
    const feList = (meta.feature_engineering || []).map((x) => `<li>${x}</li>`).join("") || "<li>—</li>";
    const folds = comp.fold_rmses?.length ? comp.fold_rmses.map((v, i) => `Fold ${i + 1}: ${v.toFixed(5)}`).join(" | ") : "—";

    document.getElementById("modal-body").innerHTML = `
      <p><strong>Status:</strong> ${comp.status}</p>
      <p><strong>Algorithm:</strong> ${meta.algorithm || "—"}</p>
      <p><strong>Mean RMSE:</strong> ${fmtNum(comp.mean_rmse, 5)} | <strong>Std:</strong> ${fmtNum(comp.std_rmse, 5)}</p>
      <p><strong>Fold Scores:</strong> ${folds}</p>
      <p><strong>Train Time:</strong> ${fmtSec(comp.train_time_sec)} | <strong>Predict Time:</strong> ${fmtSec(comp.predict_time_sec)}</p>
      ${comp.error ? `<p class="comp-error"><strong>Error:</strong> ${escapeHtml(comp.error)}</p>` : ""}
      <h4>Description</h4>
      <p>${escapeHtml(meta.description || "No description provided.")}</p>
      <h4>Preprocessing</h4>
      <ul>${prepList}</ul>
      <h4>Feature Engineering</h4>
      <ul>${feList}</ul>
    `;
    document.getElementById("detail-modal").classList.remove("hidden");
  } catch (err) {
    showBanner(err.message, "error");
  }
}

function updateSubmissionOptions(competitors) {
  const select = document.getElementById("select-submission-model");
  if (!select) return;
  const available = Object.values(competitors).filter((c) => c.status === "SUCCESS");
  for (const option of select.options) {
    if (option.value === "best") {
      option.disabled = available.length === 0;
      continue;
    }
    const model = competitors[option.value];
    option.disabled = !model || model.status !== "SUCCESS";
  }
  if (select.options[select.selectedIndex]?.disabled) select.value = "best";
  document.getElementById("btn-gen-submission").disabled = available.length === 0 || Boolean(state.status?.job?.is_running);
}

async function generateBestSubmission() {
  const btn = document.getElementById("btn-gen-submission");
  const selectedKey = document.getElementById("select-submission-model").value;
  const banner = document.getElementById("submission-banner");
  btn.disabled = true;
  showBanner("Fitting best model on full training data and generating Kaggle submission...", "info");
  try {
    const res = await fetchJson("/api/generate-submission", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ai_name: selectedKey }),
    });
    banner.innerHTML = `
      <strong>Submission Ready (${res.ai_name}):</strong>
      ${res.rows} predictions generated | Min: $${Number(res.min_price).toLocaleString()} |
      Median: $${Number(res.median_price).toLocaleString()} | Max: $${Number(res.max_price).toLocaleString()}
      <a href="${res.download_url}" download="${res.filename}">Download ${res.filename}</a>
    `;
    banner.classList.remove("hidden");
    showBanner(`Generated ${res.filename} successfully.`, "success");
  } catch (err) {
    showBanner(`Submission failed: ${err.message}`, "error");
  } finally {
    btn.disabled = !Object.values(state.results?.competitors || {}).some((c) => c.status === "SUCCESS");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("btn-run-all").addEventListener("click", runAllModels);
  document.getElementById("btn-run-selected").addEventListener("click", () => {
    const key = document.getElementById("select-model").value;
    runSingleModel(key);
  });
  document.getElementById("btn-refresh").addEventListener("click", () => {
    hideBanner();
    loadAllData();
  });
  document.getElementById("btn-view-details").addEventListener("click", () => {
    const key = document.getElementById("select-model").value;
    openModelDetails(key);
  });
  document.getElementById("btn-gen-submission").addEventListener("click", generateBestSubmission);
  document.getElementById("modal-close").addEventListener("click", () => {
    document.getElementById("detail-modal").classList.add("hidden");
  });

  document.querySelectorAll("#leaderboard-table th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc;
      else {
        state.sortKey = k;
        state.sortAsc = true;
      }
      renderLeaderboard();
    });
  });

  loadAllData();
});

