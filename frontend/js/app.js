/* ShipSafe frontend: routing, data loading, rendering. */

(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const fmt = {
    pct: (v, d = 1) => (v == null || Number.isNaN(v) ? "—" : (v * 100).toFixed(d) + "%"),
    num: (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d)),
    signed: (v, d = 3) => (v == null ? "—" : (v >= 0 ? "+" : "") + Number(v).toFixed(d)),
    time: (iso) => (iso ? new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—"),
    short: (s, n = 12) => (s ? s.slice(0, n) + (s.length > n ? "…" : "") : "—"),
  };
  const bandColour = (b) => Charts.token({ low: "--low", medium: "--medium", high: "--high" }[b] || "--text-muted");
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = { info: null, summary: null, monitoring: null, models: null, diagnosis: null, last: null };

  // ------------------------------------------------------------------ theme
  const root = document.documentElement;
  try {
    const saved = localStorage.getItem("shipsafe_theme");
    if (saved) root.dataset.theme = saved;
  } catch (_) { /* ignore */ }
  $("#theme-toggle").addEventListener("click", () => {
    const dark = root.dataset.theme === "dark" || (!root.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("shipsafe_theme", root.dataset.theme); } catch (_) { /* ignore */ }
    render(currentView());
  });

  // ------------------------------------------------------------------ toast
  let toastTimer;
  function toast(msg, ms = 3500) {
    const el = $("#toast");
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, ms);
  }

  // ------------------------------------------------------------------ routing
  const VIEWS = ["predict", "performance", "monitoring", "history"];
  function currentView() {
    const v = location.hash.replace("#", "");
    return VIEWS.includes(v) ? v : "predict";
  }
  const PAGES = {
    predict: ["Live service", "Predict a delivery"],
    performance: ["Evaluation", "Model performance"],
    monitoring: ["Operations", "Monitoring"],
    history: ["Registry", "Model history"],
  };
  function showView(v) {
    VIEWS.forEach((name) => { $(`#view-${name}`).hidden = name !== v; });
    $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === v));
    $("#page-eyebrow").textContent = PAGES[v][0];
    $("#page-title").textContent = PAGES[v][1];
    closeSidebar();
    window.scrollTo({ top: 0 });
    load(v);
  }

  // ------------------------------------------------------------------ sidebar (mobile)
  const sidebar = $("#sidebar"), scrim = $("#scrim"), shell = $(".shell");
  function closeSidebar() { sidebar.classList.remove("open"); scrim.classList.remove("open"); }
  $("#menu-btn").addEventListener("click", () => { sidebar.classList.toggle("open"); scrim.classList.toggle("open"); });
  scrim.addEventListener("click", closeSidebar);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSidebar(); });

  // desktop collapse to an icon rail, remembered per browser
  const sidebarParam = new URLSearchParams(location.search).get("sidebar");
  try {
    if (sidebarParam) localStorage.setItem("shipsafe_sidebar", sidebarParam);
    if (localStorage.getItem("shipsafe_sidebar") === "collapsed") shell.classList.add("collapsed");
  } catch (_) { if (sidebarParam === "collapsed") shell.classList.add("collapsed"); }
  $("#collapse-btn").addEventListener("click", () => {
    const collapsed = shell.classList.toggle("collapsed");
    $("#collapse-btn").title = collapsed ? "Expand sidebar" : "Collapse sidebar";
    try { localStorage.setItem("shipsafe_sidebar", collapsed ? "collapsed" : "open"); } catch (_) { /* ignore */ }
    setTimeout(() => render(currentView()), 300); // charts re-measure after the width change
  });
  window.addEventListener("hashchange", () => showView(currentView()));
  window.addEventListener("resize", debounce(() => render(currentView()), 150));

  function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

  // ------------------------------------------------------------------ health
  async function checkHealth() {
    const el = $("#api-status");
    try {
      const h = await API.health();
      el.className = "status ok";
      $(".status-text", el).textContent = "API online";
      $("#sidebar-model").textContent = `production · v${h.model_version}`;
      $("#chip-version").textContent = `model v${h.model_version}`;
    } catch (e) {
      el.className = "status down";
      $(".status-text", el).textContent = e.status === 503 ? "API up · no model" : "API unreachable";
      $("#sidebar-model").textContent = API.base;
    }
    $("#footer-api").textContent = API.base;
    if (!state.info) {
      state.info = await API.modelInfo().catch(() => null);
      if (state.info) $("#chip-auc").textContent = `test AUC ${fmt.num(state.info.test_auc)}`;
    }
  }

  // ------------------------------------------------------------------ loaders
  async function load(view) {
    try {
      if (view === "predict") {
        [state.summary, state.info] = await Promise.all([
          API.summary().catch(() => null),
          state.info || API.modelInfo().catch(() => null),
        ]);
        if (!state.monitoring) state.monitoring = await API.monitoring().catch(() => null);
      } else if (view === "performance") {
        [state.info, state.diagnosis] = await Promise.all([API.modelInfo(), API.diagnosis().catch(() => [])]);
      } else if (view === "monitoring") {
        [state.monitoring, state.summary] = await Promise.all([API.monitoring().catch((e) => ({ error: e.message })), API.summary().catch(() => null)]);
      } else if (view === "history") {
        state.models = await API.models();
      }
    } catch (e) {
      toast(e.message);
    }
    render(view);
  }

  function renderStrip() {
    const info = state.info, sum = state.summary, lp = state.monitoring?.live_performance;
    if (info) {
      $("#strip-version").textContent = `v${info.version}`;
      $("#strip-auc").innerHTML = `${fmt.num(info.test_auc)}<span class="sub">baseline ${fmt.num(info.baseline_test_auc)}</span>`;
    }
    if (lp) $("#strip-live").innerHTML = `${fmt.num(lp.auc)}<span class="sub">${lp.rows} with outcomes</span>`;
    else if (sum?.live) $("#strip-live").innerHTML = `${fmt.num(sum.live.auc)}<span class="sub">${sum.live.rows} with outcomes</span>`;
    if (sum) $("#strip-count").innerHTML = `${sum.total ?? 0}<span class="sub">${sum.mean_latency_ms != null ? sum.mean_latency_ms.toFixed(1) + " ms avg" : ""}</span>`;
  }

  function render(view) {
    if (view === "predict") { renderStrip(); renderRecent(); }
    if (view === "performance") renderPerformance();
    if (view === "monitoring") renderMonitoring();
    if (view === "history") renderHistory();
    if (state.last && view === "predict") Charts.gauge($("#gauge"), state.last.p_late, state.last.risk_band);
  }

  // ------------------------------------------------------------------ predict
  const form = $("#predict-form");
  (function initForm() {
    const now = new Date(Date.now() + 5 * 3600 * 1000); // Karachi = UTC+5, no DST
    form.date.value = now.toISOString().slice(0, 10);
    form.time.value = now.toISOString().slice(11, 16);
    updateUtcPreview();
  })();
  form.addEventListener("input", updateUtcPreview);
  $$(".hour-presets button").forEach((b) => b.addEventListener("click", () => { form.time.value = b.dataset.hour; updateUtcPreview(); }));

  function toUtc() {
    if (!form.date.value || !form.time.value) return null;
    const local = new Date(`${form.date.value}T${form.time.value}:00+05:00`);
    return local.toISOString().replace(/\.\d{3}Z$/, "Z");
  }
  function updateUtcPreview() {
    const utc = toUtc();
    $("#predict-utc").textContent = utc ? `sent as ${utc}` : "";
  }

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const err = $("#predict-error");
    err.hidden = true;
    if (!form.reportValidity()) return;
    const payload = {
      driver_id: form.driver_id.value.trim(),
      pickup_time_utc: toUtc(),
      distance_km: Number(form.distance_km.value),
      parcel_weight_kg: Number(form.parcel_weight_kg.value),
      raining: form.raining.checked ? 1 : 0,
    };
    if (form.delivery_id.value.trim()) payload.delivery_id = form.delivery_id.value.trim();
    const btn = $("#predict-btn");
    btn.disabled = true; btn.textContent = "Scoring…";
    try {
      const res = await API.predict(payload);
      state.last = res;
      showResult(res, payload);
      state.summary = await API.summary().catch(() => state.summary);
      renderRecent();
    } catch (e) {
      err.textContent = e.message;
      err.hidden = false;
    } finally {
      btn.disabled = false; btn.textContent = "Score delivery";
    }
  });

  // ------------------------------------------------------------------ notify customer
  let previewLoaded = false;
  async function loadPreview() {
    if (!state.last) return null;
    const p = await API.notifyPreview(state.last.request_id);
    $("#np-subject").textContent = p.subject;
    $("#np-body").value = p.body;
    $("#notify-preview").hidden = false;
    $("#notify-mode").hidden = !p.dry_run;
    previewLoaded = true;
    return p;
  }
  function notifyStatus(kind, text) {
    const el = $("#notify-status");
    el.className = `notify-status ${kind}`;
    el.textContent = text;
    el.hidden = false;
  }
  $("#notify-preview-btn").addEventListener("click", async () => {
    try { await loadPreview(); } catch (e) { notifyStatus("failed", e.message); }
  });
  // text / html preview tabs; the html frame is re-rendered from the edited text
  function refreshHtmlPreview() {
    if (!state.last) return;
    const url = `${API.base}/notify/preview/${state.last.request_id}/html?body=${encodeURIComponent($("#np-body").value)}`;
    $("#np-frame").src = url;
  }
  $$(".seg button").forEach((b) => b.addEventListener("click", () => {
    $$(".seg button").forEach((x) => x.classList.toggle("active", x === b));
    const showHtml = b.dataset.np === "html";
    $("#np-body").hidden = showHtml;
    $("#np-frame").hidden = !showHtml;
    if (showHtml) refreshHtmlPreview();
  }));
  $("#np-body").addEventListener("input", debounce(() => { if (!$("#np-frame").hidden) refreshHtmlPreview(); }, 400));
  $("#notify-send-btn").addEventListener("click", async () => {
    const email = $("#notify-email");
    if (!email.value || !email.checkValidity()) { email.focus(); notifyStatus("failed", "Enter a valid customer email address."); return; }
    const btn = $("#notify-send-btn");
    btn.disabled = true;
    try {
      if (!previewLoaded) await loadPreview();
      const r = await API.notify({ request_id: state.last.request_id, to_email: email.value, message: $("#np-body").value });
      const msg = { sent: `Email sent to ${email.value} (${r.risk_band} template).`,
                    dry_run: `Dry run: email rendered for ${email.value} but SMTP is not configured. Fill SMTP_USER and SMTP_PASSWORD in .env to send for real.` }[r.status] || r.detail;
      notifyStatus(r.status, msg);
      state.summary = await API.summary().catch(() => state.summary);
    } catch (e) {
      notifyStatus("failed", e.message);
    } finally { btn.disabled = false; }
  });

  function showResult(res, payload) {
    previewLoaded = false;
    $("#notify-preview").hidden = true;
    $("#notify-status").hidden = true;
    $("#result-empty").hidden = true;
    const box = $("#result");
    box.hidden = false;
    box.classList.remove("fade"); void box.offsetWidth; box.classList.add("fade");
    Charts.gauge($("#gauge"), res.p_late, res.risk_band);
    $("#gauge-value").textContent = fmt.pct(res.p_late, 0);
    const band = $("#gauge-band");
    band.textContent = `${res.risk_band} risk`;
    band.className = `gauge-band band-${res.risk_band}`;
    const f = res.features;
    const notes = {
      low: "Likely on time. No action needed.",
      medium: "Worth watching. Consider a courtesy message if the route is busy.",
      high: "Warn the customer now and consider re-planning.",
    };
    $("#result-note").textContent = notes[res.risk_band];
    const rows = [
      ["hour (Karachi)", `${f.hour}:00`, `from ${payload.pickup_time_utc}`],
      ["distance_km", f.distance_km, ""],
      ["parcel_weight_kg", f.parcel_weight_kg, ""],
      ["raining", f.raining, ""],
      ["driver_late_rate", fmt.num(f.driver_late_rate), f.driver_deliveries === 0 ? "unknown driver → global rate" : "smoothed, point-in-time"],
      ["driver_deliveries", f.driver_deliveries, "before this pickup"],
    ];
    $("#feature-table").innerHTML = rows.map(([k, v, note]) =>
      `<tr><td><code>${esc(k)}</code></td><td class="num">${esc(v)}</td><td class="muted small">${esc(note)}</td></tr>`).join("");
    $("#result-meta").textContent = `model version ${res.model_version} · request ${res.request_id.slice(0, 8)}`;
  }

  function renderRecent() {
    const tb = $("#recent-table tbody");
    const rows = state.summary?.recent || [];
    if (!rows.length) { tb.innerHTML = `<tr><td colspan="6" class="muted">No predictions yet</td></tr>`; return; }
    tb.innerHTML = rows.map((r) => `<tr>
      <td class="muted small">${esc(fmt.time(r.predicted_at))}</td>
      <td class="num">${esc(r.delivery_id || "—")}</td>
      <td class="num">${esc(r.driver_id)}</td>
      <td class="num">${fmt.pct(r.p_late)}</td>
      <td><span class="pill band-${esc(r.risk_band)}">${esc(r.risk_band)}</span></td>
      <td class="num">v${esc(r.model_version)}</td></tr>`).join("");
  }

  // ------------------------------------------------------------------ performance
  function renderPerformance() {
    const info = state.info;
    if (info) {
      $("#kpi-version").textContent = `v${info.version}`;
      $("#kpi-auc").textContent = fmt.num(info.test_auc);
      $("#kpi-auc-sub").textContent = info.baseline_test_auc != null ? `${fmt.signed(info.test_auc - info.baseline_test_auc)} vs baseline` : "";
      $("#kpi-auc-sub").className = "kpi-sub " + (info.test_auc >= info.baseline_test_auc ? "good" : "bad");
      $("#kpi-baseline").textContent = fmt.num(info.baseline_test_auc);
      $("#kpi-test-range").textContent = info.date_ranges?.test || "—";
      $("#kpi-train-range").textContent = `trained ${info.date_ranges?.train || "—"}`;
      $("#plot-roc").src = API.plot("roc_curve");
      $("#plot-cal").src = API.plot("calibration_curve");
      $("#plot-imp").src = API.plot("feature_importance");
      $("#provenance").innerHTML = [
        ["Model", info.model_name], ["Version", info.version], ["Trained at", info.trained_at],
        ["Train window", info.date_ranges?.train], ["Validation window", info.date_ranges?.valid],
        ["Test window", info.date_ranges?.test], ["Data SHA-256", info.data_sha256],
        ["Git commit", info.git_commit], ["Features", (info.features || []).join(", ")],
        ["Risk bands", `low < ${fmt.pct(info.risk_bands?.low, 0)} · medium < ${fmt.pct(info.risk_bands?.medium, 0)} · else high`],
      ].map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v ?? "—")}</dd>`).join("");
    }
    const diag = state.diagnosis || [];
    const tb = $("#diag-table tbody");
    tb.innerHTML = diag.map((r, i) => `<tr class="${i === diag.length - 1 ? "highlight" : ""}">
      <td>${esc(r.variant)}</td><td class="num">${fmt.num(r.offline_auc)}</td><td class="num">${fmt.num(r.live_auc)}</td>
      <td class="num">${fmt.signed(r.gap)}</td><td class="num">${fmt.pct(r.low_risk_late_rate)}</td></tr>`).join("")
      || `<tr><td colspan="5" class="muted">Run <code>make diagnose</code> to generate this table</td></tr>`;
    if (diag.length) {
      const cats = diag.map((r) => r.variant.replace(/\s*\(.*\)/, ""));
      Charts.grouped($("#diag-chart"), cats, [
        { name: "Offline AUC", colour: Charts.token("--text-muted"), values: diag.map((r) => r.offline_auc) },
        { name: "Live AUC", colour: Charts.token("--primary"), values: diag.map((r) => r.live_auc) },
      ], { max: 1, height: 280 });
    }
  }

  // ------------------------------------------------------------------ monitoring
  function renderMonitoring() {
    const rep = state.monitoring, sum = state.summary;
    const banner = $("#mon-banner");
    if (!rep || rep.error) {
      banner.className = "banner";
      $(".pill", banner).textContent = "—";
      $("#mon-banner-text").textContent = rep?.error || "No monitoring report yet. Run `make monitor` or `make monitor-store`.";
    } else {
      const s = rep.status.toLowerCase();
      banner.className = `banner ${s}`;
      const pill = $(".pill", banner);
      pill.textContent = rep.status; pill.className = `pill ${s}`;
      $("#mon-banner-text").textContent = `Report ${fmt.time(rep.generated_at)} · model v${rep.model_version} · ${rep.current_rows} live rows vs ${rep.reference_rows} reference rows`;

      const drift = rep.feature_drift || [];
      Charts.hbar($("#drift-chart"), drift.map((d) => ({
        label: d.feature, value: d.psi,
        colour: Charts.token({ stable: "--low", drifting: "--medium", drifted: "--high" }[d.status]),
      })), { thresholds: [{ value: 0.10, label: "warn" }, { value: 0.25, label: "alert" }], max: Math.max(0.3, ...drift.map((d) => d.psi * 1.2)), height: 240 });
      $("#drift-table tbody").innerHTML = drift.map((d) => `<tr>
        <td><code>${esc(d.feature)}</code></td><td class="num">${fmt.num(d.psi, 4)}</td><td class="num">${fmt.num(d.ks_p, 3)}</td>
        <td class="num">${fmt.num(d.reference_mean)}</td><td class="num">${fmt.num(d.current_mean)}</td>
        <td><span class="pill ${esc(d.status)}">${esc(d.status)}</span></td></tr>`).join("");

      const pd = rep.prediction_drift || {};
      $("#kpi-mean-p").textContent = fmt.pct(pd.current_mean);
      $("#kpi-mean-p-sub").textContent = pd.relative_shift != null ? `${fmt.signed(pd.relative_shift * 100, 1)}% vs reference` : "";
      $("#kpi-mean-p-sub").className = "kpi-sub " + (Math.abs(pd.relative_shift || 0) > 0.3 ? "bad" : "good");

      const lp = rep.live_performance;
      if (lp) {
        $("#kpi-live-auc").textContent = fmt.num(lp.auc);
        $("#kpi-live-sub").textContent = `${fmt.signed(-lp.drop)} vs test AUC ${fmt.num(lp.test_auc)} · ${lp.rows} with outcomes`;
        $("#kpi-live-sub").className = "kpi-sub " + (lp.drop > 0.05 ? "bad" : "good");
      }
      const bands = rep.bands || [];
      if (bands.length) {
        Charts.vbar($("#band-chart"), bands.map((b) => ({ label: `${b.band} (${b.deliveries})`, value: b.late_rate || 0, colour: bandColour(b.band) })),
          { yFormat: (v) => fmt.pct(v, 0), max: 0.6, height: 240 });
      }
      const alerts = rep.alerts || [];
      const badge = $("#nav-alert-badge");
      badge.hidden = !alerts.length;
      badge.textContent = alerts.length;
      $("#alerts").innerHTML = alerts.length
        ? alerts.map((a) => `<li class="${esc(a.severity)}"><span class="pill ${esc(a.severity)}">${esc(a.severity)}</span><span><b>${esc(a.signal)}</b>: ${esc(a.message)}</span></li>`).join("")
        : `<li class="muted">No alerts. All signals within thresholds.</li>`;
    }
    if (sum) {
      $("#kpi-preds").textContent = sum.total ?? "—";
      $("#kpi-outcomes").textContent = sum.live?.rows ?? (sum.total ? "0" : "—");
      if (sum.live && !rep?.live_performance) {
        $("#kpi-live-auc").textContent = fmt.num(sum.live.auc);
        $("#kpi-live-sub").textContent = `${sum.live.rows} deliveries with outcomes`;
      }
      const days = sum.per_day || [];
      if (days.length) {
        Charts.vbar($("#volume-chart"), days.slice(-14).map((d) => ({ label: d.day.slice(5), value: d.volume, colour: Charts.token("--primary") })), { height: 200 });
      }
      if (sum.live?.bands?.length && !rep?.bands?.length) {
        Charts.vbar($("#band-chart"), sum.live.bands.map((b) => ({ label: `${b.band} (${b.deliveries})`, value: b.late_rate || 0, colour: bandColour(b.band) })),
          { yFormat: (v) => fmt.pct(v, 0), max: 0.6, height: 240 });
      }
    }
  }

  // ------------------------------------------------------------------ history
  function renderHistory() {
    const models = state.models || [];
    const prod = models.find((m) => m.alias === "production");
    const prev = models.find((m) => m.alias === "previous");
    $("#rollback-btn").disabled = !prev;
    $("#history-note").textContent = prod
      ? `Production is v${prod.version}${prev ? `, previous is v${prev.version}` : ", no previous version to roll back to"}. ${models.length} versions in the registry.`
      : "No production model yet. Run make train.";
    $("#timeline").innerHTML = models.map((m) => `
      <div class="version ${esc(m.alias)}">
        <div><div class="vnum">v${esc(m.version)}</div>${m.alias ? `<span class="pill ${esc(m.alias)}">${esc(m.alias)}</span>` : ""}</div>
        <div>
          <div class="vmeta">
            <span>${esc(fmt.time(m.created_at))}</span>
            <span>trained ${esc(m.train_date_range || "—")}</span>
            <span>tested ${esc(m.test_date_range || "—")}</span>
            <span title="${esc(m.data_sha256)}">data ${esc(fmt.short(m.data_sha256))}</span>
            <span>git ${esc(m.git_commit || "—")}</span>
          </div>
          <div class="vreason"><span class="pill ${esc(m.gate_decision || "neutral")}">${esc(m.gate_decision || "no gate")}</span> ${esc(m.gate_reason)}</div>
        </div>
        <div class="vauc"><b>${fmt.num(m.test_auc)}</b><br><span class="muted small">baseline ${fmt.num(m.baseline_test_auc)}</span></div>
      </div>`).join("") || `<p class="muted">No versions yet.</p>`;
  }

  $("#reload-btn").addEventListener("click", async () => {
    try {
      const r = await API.reload();
      toast(`Production model: v${r.previous_version} → v${r.current_version}`);
      await checkHealth();
      load("history");
    } catch (e) { toast(e.message); }
  });
  $("#rollback-btn").addEventListener("click", async () => {
    const prev = (state.models || []).find((m) => m.alias === "previous");
    if (!prev || !confirm(`Roll production back to v${prev.version}?`)) return;
    try {
      const r = await API.rollback("rollback from frontend");
      toast(`Production is now v${r.production_version}; v${r.previous_version} is previous`);
      await checkHealth();
      load("history");
    } catch (e) { toast(e.message); }
  });

  // ------------------------------------------------------------------ boot
  checkHealth();
  setInterval(checkHealth, 30000);
  showView(currentView());
  // ?demo=1 scores the pre-filled delivery on load (screenshots, presentations)
  if (new URLSearchParams(location.search).get("demo") && currentView() === "predict") {
    form.time.value = "18:00";
    updateUtcPreview();
    form.requestSubmit();
  }
})();
