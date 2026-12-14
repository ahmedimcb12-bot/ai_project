// ============================================================================
// insights.js - model insight panel, dashboard charts, portfolio extras
// (loaded after app.js; uses Chart.js already on the page)
// ============================================================================
const C = {
  up: "#35c46a", down: "#f0524d", neutral: "#9aa0ac", accent: "#e8a13c",
  text: "#9c9ca6", grid: "rgba(255,255,255,0.07)",
};
const charts = {};   // name -> Chart instance (destroyed before redraw)

function sigCls(s) { return String(s || "hold").toLowerCase().replace("_", "-"); }
function sigLabel(s) { return String(s || "HOLD").replace("_", " "); }
// Do not show the placeholder 50% from an untrained stock.
const modelAvailable = (s) => s?.model_available ?? Boolean(s?.trust?.train_rows || s?.n > 0);
const pUpText = (s) => (!modelAvailable(s) ? "--" : `${(s.p_up * 100).toFixed(1)}%`);
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

function mkChart(name, canvasId, config) {
  if (charts[name]) charts[name].destroy();
  const el = document.getElementById(canvasId);
  if (!el) return;
  config.options = Object.assign({ responsive: true, maintainAspectRatio: true }, config.options || {});
  config.options.plugins = Object.assign({ legend: { labels: { color: C.text } } }, config.options.plugins || {});
  charts[name] = new Chart(el, config);
}
const axis = (extra = {}) => Object.assign({ ticks: { color: C.text }, grid: { color: C.grid } }, extra);

// ---------------- Stock analysis: model insight ----------------
function renderModelInsight(m) {
  const box = document.getElementById("insightMetrics");
  const trustPanel = document.getElementById("trustPanel");
  const chartPanels = document.querySelector(".insight-charts");
  if (!modelAvailable(m)) {
    ["regime", "why"].forEach((name) => {
      if (charts[name]) {
        charts[name].destroy();
        delete charts[name];
      }
    });
    box.classList.add("insight-unavailable");
    const reason = m?.reasons?.[0];
    box.textContent = m
      ? reason
        ? readableError(reason)
        : "No comparable model observations are available for this ticker."
      : "The Vercel API did not return model details. Check the latest deployment and confirm its trained model artifacts are included.";
    chartPanels.classList.add("is-hidden");
    trustPanel.classList.add("is-hidden");
    return;
  }

  box.classList.remove("insight-unavailable");
  chartPanels.classList.remove("is-hidden");
  trustPanel.classList.remove("is-hidden");

  const retColor = m.mu >= 0 ? "var(--color-success)" : "var(--color-danger)";
  const horizon = m.horizon || 5;
  const card = (label, value, sub = "", color = "") =>
    `<div class="insight-card"><span class="metric-label">${label}</span>
     <span class="metric-value" style="${color ? "color:" + color : ""}">${value}</span>
     <span class="insight-note">${sub}</span></div>`;

  box.innerHTML =
    card(`P(Up), next ${horizon} trading days`, pct(m.p_up, 1),
         `as of ${m.as_of || "unknown date"} · base rate ${pct(m.trust?.base_rate || 0)}`) +
    card("Expected return", `${(m.mu * 100).toFixed(2)}%`, `${horizon}-day horizon`, retColor) +
    card("Risk (σ)", `${(m.sigma * 100).toFixed(2)}%`, `std of ${horizon}-day return`) +
    card("Similar past days (n)", m.n, m.n === 0 ? "no exact matches; probability still available" : m.n >= 20 ? "enough history" : "too few: low trust") +
    card("Market regime", m.regime, `belief ${pct(m.regime_belief)} · ${m.regime_switches} switches/20d`) +
    card("CSP trust check", m.csp_pass ? "PASS" : "FAIL", m.csp_pass ? "signal allowed" : (m.reasons?.[0] || ""),
         m.csp_pass ? "var(--color-success)" : "var(--color-danger)");

  // Regime belief (HMM filtered probabilities)
  const rp = m.regime_probs || {};
  mkChart("regime", "regimeChart", {
    type: "bar",
    data: {
      labels: ["Bear", "Sideways", "Bull"],
      datasets: [{ data: ["Bear", "Sideways", "Bull"].map((k) => (rp[k] || 0) * 100),
                   backgroundColor: [C.down, C.neutral, C.up], borderRadius: 4 }],
    },
    options: { plugins: { legend: { display: false } },
               scales: { x: axis(), y: axis({ min: 0, max: 100, title: { display: true, text: "%", color: C.text } }) } },
  });

  // Why: log likelihood ratio per evidence label (>0 pushes Up, <0 pushes Down)
  const w = m.why || [];
  mkChart("why", "whyChart", {
    type: "bar",
    data: {
      labels: w.map((x) => `${x.feature}=${x.value}`),
      datasets: [{ data: w.map((x) => Math.log(Math.max(x.ratio, 1e-6))),
                   backgroundColor: w.map((x) => (x.ratio >= 1 ? C.up : C.down)), borderRadius: 4 }],
    },
    options: { indexAxis: "y",
      plugins: { legend: { display: false },
                 tooltip: { callbacks: { label: (c) => `likelihood ratio x${Math.exp(c.parsed.x).toFixed(2)}` } } },
      scales: { x: axis({ title: { display: true, text: "← pushes Down | pushes Up →", color: C.text } }), y: axis() } },
  });

  // Trust panel
  const t = m.trust || {}, v = t.val || {}, te = t.test || {};
  const beats = (o) => (o.brier != null && o.brier < o.baseline);
  const line = (name, o) => o.brier == null ? `${name}: not enough data`
    : `${name}: Brier ${o.brier.toFixed(4)} vs baseline ${o.baseline.toFixed(4)} ` +
      `(${beats(o) ? "✅ beats baseline" : "⚠️ no better than baseline"}), accuracy ${pct(o.accuracy, 1)} on ${o.n} days`;
  const warn = (m.warnings || []).map((x) => `<div class="trust-warn">⚠️ ${x}</div>`).join("");
  trustPanel.innerHTML = `
    <h4>Can I trust this?</h4>
    <div>${line("Validation", v)}</div><div>${line("Test (held-out)", te)}</div>
    <div>Trained on ${t.train_rows || "?"} days · model age ${t.model_age_days ?? "?"} day(s)</div>${warn}
    <div class="trust-foot">Educational model output, not financial advice. Typical honest accuracy on stocks is only 52–56%.</div>`;
}

// ---------------- Dashboard charts ----------------
function renderDashboardCharts(results) {
  const order = ["BUY", "HOLD", "SELL"];
  const counts = order.map((s) => results.filter((r) => r.signal === s).length);
  mkChart("dist", "signalDistChart", {
    type: "doughnut",
    data: { labels: order.map(sigLabel), datasets: [{ data: counts,
            backgroundColor: [C.up, C.accent, C.down], borderColor: "#141418" }] },
    options: { plugins: { legend: { position: "bottom", labels: { color: C.text } } } },
  });

  const called = results.filter(modelAvailable).sort((a, b) => b.p_up - a.p_up).slice(0, 8);
  const note = document.getElementById("topPupNote");
  if (!called.length) {
    if (charts.top) { charts.top.destroy(); charts.top = null; }
    note.textContent = results.length
      ? "No trained model probabilities are available for comparison."
      : "No stock data is available for comparison.";
    return;
  }
  note.textContent = "";
  mkChart("top", "topPupChart", {
    type: "bar",
    data: { labels: called.map((r) => r.ticker),
            datasets: [{ data: called.map((r) => r.p_up * 100),
                         backgroundColor: called.map((r) => ({ BUY: C.up, SELL: C.down }[r.signal] || C.accent)),
                         borderRadius: 4 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false } },
               scales: { x: axis({ min: 0, max: 100 }), y: axis() } },
  });
}

// ---------------- Portfolio extras (LP result + allocation chart) ----------------
function renderPortfolioExtras(data) {
  const s = data.summary || {};
  const el = document.getElementById("portfolioExtras");
  const item = (k, v) => `<div class="summary-card"><span class="summary-label">${k}</span><span class="summary-value">${v}</span></div>`;
  el.innerHTML = `<div class="summary-grid">
      ${item("Expected 5-day return", (s.expected_return_5d_pct ?? 0).toFixed(2) + "%")}
      ${item("Portfolio risk (5d σ)", (s.risk_5d_pct ?? 0).toFixed(2) + "%")}
      ${item("Cash", (100 - (s.percent_invested ?? 0)).toFixed(1) + "%")}
      ${item("Rebalance in", (s.rebalance_days ?? 5) + " trading days")}
    </div>
    <p class="chart-note">${s.eligible_count ?? 0} stocks passed the ${s.risk_level} rules (CSP); weights by linear programming
      (${s.lp_status}); max ${s.max_weight_pct}% per stock, risk limit ${(s.risk_limit_pct ?? 0).toFixed(2)}%.</p>
    <div class="alloc-chart"><canvas id="allocChart"></canvas></div>`;

  const labels = data.stocks.map((x) => x.ticker).concat(["CASH"]);
  const vals = data.stocks.map((x) => x.allocation_percent).concat([100 - (s.percent_invested ?? 0)]);
  const palette = ["#e8a13c", "#35c46a", "#6b93e0", "#c084fc", "#f0524d", "#22d3ee", "#f59e0b", "#3a3a44"];
  mkChart("alloc", "allocChart", {
    type: "doughnut",
    data: { labels, datasets: [{ data: vals, backgroundColor: labels.map((_, i) => (labels[i] === "CASH" ? "#3a3a44" : palette[i % 7])), borderColor: "#141418" }] },
    options: { plugins: { legend: { position: "right", labels: { color: C.text } } } },
  });
}
