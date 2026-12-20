/* ShipSafe frontend: routing, data loading, rendering. */

(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const fmt = {
    pct: (v, d = 1) => (v == null || Number.isNaN(v) ? "—" : (v * 100).toFixed(d) + "%"),
    num: (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d)),
    signed: (v, d = 3) => (v == null ? "—" : (v >= 0 ? "+" : "") + Number(v).toFixed(d)),
    time: (iso) => (iso ? new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—"),
    day: (iso) => new Date(iso).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }),
    short: (s, n = 12) => (s ? s.slice(0, n) + (s.length > n ? "…" : "") : "—"),
  };
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = { info: null, summary: null, monitoring: null, models: null, diagnosis: null, evaluation: null, pipeline: null, last: null, allRecent: false };

  // Plain names for the model's inputs. unit formats an average for the drift table.
  const FEATURES = {
    hour: ["Pickup hour", (v) => `${String(Math.floor(v)).padStart(2, "0")}:${String(Math.floor((v % 1) * 60)).padStart(2, "0")}`],
    distance_km: ["Distance", (v) => `${v.toFixed(1)} km`],
    parcel_weight_kg: ["Parcel weight", (v) => `${v.toFixed(1)} kg`],
    raining: ["Rain", (v) => fmt.pct(v, 0)],
    driver_late_rate: ["Driver's late rate", (v) => fmt.pct(v)],
    driver_deliveries: ["Driver's past deliveries", (v) => v.toFixed(1)],
  };
  const ICONS = { hour: "hour", distance_km: "distance", parcel_weight_kg: "weight", raining: "rain", driver_late_rate: "driver", driver_deliveries: "parcel" };
  const icon = (name) => `<svg class="ico" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const at = (v, lo, hi) => `${(Math.max(0, Math.min(1, (v - lo) / (hi - lo))) * 100).toFixed(2)}%`;
  // Thin meter under a headline figure; the tick is what it is compared with.
  const meter = (v, lo, hi, tick) => (v == null ? "" : `<span class="mini"><i style="width:${at(v, lo, hi)}"></i>${tick == null ? "" : `<em style="left:${at(tick, lo, hi)}"></em>`}</span>`);
  const spark = (days) => {
    const most = Math.max(...days.map((d) => d.volume), 1);
    return `<span class="spark">${days.slice(-14).map((d) => `<i style="height:${at(d.volume, 0, most)}"></i>`).join("")}</span>`;
  };
  const featureName = (f) => FEATURES[f]?.[0] || f;
  const featureAvg = (f, v) => (v == null ? "—" : FEATURES[f] ? FEATURES[f][1](v) : fmt.num(v));
  const count = (n) => Number(n).toLocaleString("en");
  const monthDay = (d) => new Date(`${d}T00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  // "2026-10-01 to 2026-10-31" becomes "Oct 1 to Oct 31"
  const range = (r) => (r ? r.split(" to ").map(monthDay).join(" to ") : "—");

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
  const VIEWS = ["predict", "performance", "monitoring", "history", "pipeline"];
  function currentView() {
    const v = location.hash.replace("#", "");
    return VIEWS.includes(v) ? v : "predict";
  }
  const PAGES = {
    predict: "Predict a delivery",
    performance: "Model performance",
    monitoring: "Monitoring",
    history: "Model history",
    pipeline: "MLOps pipeline",
  };
  function showView(v) {
    if (v !== "pipeline") endTour();
    VIEWS.forEach((name) => { $(`#view-${name}`).hidden = name !== v; });
    $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === v));
    $("#page-title").textContent = PAGES[v];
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
      $("#sidebar-model").textContent = `Model v${h.model_version} in production`;
      $("#chip-version").textContent = `Model v${h.model_version}`;
    } catch (e) {
      el.className = "status down";
      $(".status-text", el).textContent = e.status === 503 ? "API up · no model" : "API unreachable";
      $("#sidebar-model").textContent = API.base;
    }
    if (!state.info) {
      state.info = await API.modelInfo().catch(() => null);
      if (state.info) $("#chip-auc").textContent = `AUC ${fmt.num(state.info.test_auc)}`;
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
        [state.info, state.diagnosis, state.evaluation] = await Promise.all([
          API.modelInfo(), API.diagnosis().catch(() => []), API.evaluation().catch(() => null)]);
      } else if (view === "monitoring") {
        [state.monitoring, state.summary] = await Promise.all([API.monitoring().catch((e) => ({ error: e.message })), API.summary().catch(() => null)]);
      } else if (view === "history") {
        state.models = await API.models();
      } else if (view === "pipeline") {
        state.pipeline = await API.pipeline();
      }
    } catch (e) {
      toast(e.message);
    }
    render(view);
  }

  function renderStrip() {
    const info = state.info, sum = state.summary, live = state.monitoring?.live_performance || sum?.live;
    if (info) {
      $("#strip-version").innerHTML = `v${esc(info.version)}<span class="sub">trained ${esc(monthDay((info.trained_at || "").slice(0, 10)))}</span>`;
      $("#strip-auc").innerHTML = `${fmt.num(info.test_auc)}${meter(info.test_auc, 0.5, 1, info.baseline_test_auc)}<span class="sub">baseline ${fmt.num(info.baseline_test_auc)}</span>`;
    }
    if (live) $("#strip-live").innerHTML = `${fmt.num(live.auc)}${meter(live.auc, 0.5, 1, live.test_auc)}<span class="sub">${count(live.rows)} with outcomes</span>`;
    if (sum) $("#strip-count").innerHTML = `${count(sum.total ?? 0)}${spark(sum.per_day || [])}<span class="sub">${sum.mean_latency_ms != null ? sum.mean_latency_ms.toFixed(1) + " ms each" : ""}</span>`;
  }

  function render(view) {
    if (view === "predict") { renderStrip(); renderRecent(); }
    if (view === "performance") renderPerformance();
    if (view === "monitoring") renderMonitoring();
    if (view === "history") renderHistory();
    if (view === "pipeline") renderPipeline();
    if (state.last && view === "predict") Charts.gauge($("#gauge"), state.last.p_late, state.last.risk_band);
  }

  // ------------------------------------------------------------------ predict
  const form = $("#predict-form");
  // Live weather sets the rain switch. If the user sets it differently, their choice stays.
  let weather = null, rainByHand = false, weatherFor = null;
  const askWeather = debounce(async () => {
    const utc = toUtc(), hour = utc?.slice(0, 13);
    if (!utc || appShell.hidden || hour === weatherFor) return;
    weatherFor = hour;
    const w = await API.weather(utc).catch(() => null);
    if (hour !== weatherFor) return; // the pickup time changed while waiting
    weather = w?.available ? w : null;
    if (!weather) weatherFor = null; // ask again on the next change
    if (weather && form.raining.checked === weather.raining) rainByHand = false; // they agree again
    if (weather && !rainByHand) form.raining.checked = weather.raining;
    showWeather();
  }, 250);
  function showWeather() {
    const live = weather && `${Math.round(weather.temperature_c)} °C and ${weather.raining ? "raining" : "dry"} in Karachi then (Open-Meteo)`;
    $("#weather-note").textContent = !weather ? "No live weather for this time, set it yourself" : rainByHand ? `Set by you. Live weather: ${live}` : live;
  }
  form.raining.addEventListener("change", () => {
    rainByHand = !!weather && form.raining.checked !== weather.raining;
    if (weather) showWeather();
  });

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
    askWeather();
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
      renderWhy(payload, res);
      renderHours(payload, res);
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
    const path = `/notify/preview/${state.last.request_id}/html?body=${encodeURIComponent($("#np-body").value)}`;
    API.fetchText(path).then((html) => { $("#np-frame").srcdoc = html; }).catch((e) => notifyStatus("failed", e.message));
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
    $("#gauge-value").innerHTML = `${Math.round(res.p_late * 100)}<small>%</small>`;
    const band = $("#gauge-band");
    band.textContent = `${res.risk_band} risk`;
    band.className = `gauge-band band-${res.risk_band}`;
    $("#result-card").dataset.band = res.risk_band;
    const f = res.features;
    const notes = {
      low: "Likely on time. No action needed.",
      medium: "Worth watching. Consider a courtesy message if the route is busy.",
      high: "Warn the customer now and consider re-planning.",
    };
    $("#result-note").textContent = notes[res.risk_band];
    const rows = [
      ["hour", "Pickup hour", `${String(f.hour).padStart(2, "0")}:00`, "Karachi time"],
      ["distance", "Distance", `${f.distance_km} km`],
      ["weight", "Parcel weight", `${f.parcel_weight_kg} kg`],
      ["rain", "Rain", f.raining ? "Yes" : "No"],
      ["driver", "Driver's late rate", fmt.pct(f.driver_late_rate, 0), f.driver_deliveries
        ? `from ${f.driver_deliveries} earlier ${f.driver_deliveries === 1 ? "delivery" : "deliveries"}` : "new driver, so the average is used"],
    ];
    $("#feature-table").innerHTML = rows.map(([ic, k, v, note]) =>
      `<dt>${icon(ic)}${esc(k)}</dt><dd><b>${esc(v)}</b>${note ? ` <span class="muted small">${esc(note)}</span>` : ""}</dd>`).join("");
    $("#result-meta").textContent = `Model v${res.model_version}, request ${res.request_id.slice(0, 8)}`;
  }

  // Why this percentage: a waterfall from the average delivery to this one.
  async function renderWhy(payload, res) {
    const why = await API.explain(payload).catch(() => null);
    if (state.last !== res) return; // a newer score replaced this one
    $("#why-box").hidden = !why;
    $("#saw-box").hidden = !!why; // the waterfall names the same details
    if (!why) return;
    const f = res.features, start = Math.round(why.average * 100), end = Math.round(res.p_late * 100);
    // Whole percentages that still add up: the largest remainders get the leftover points.
    const parts = why.reasons.map((r) => ({ ...r, shown: Math.floor(r.effect * 100) }));
    const left = end - start - parts.reduce((sum, r) => sum + r.shown, 0);
    [...parts].sort((a, b) => (b.effect * 100 - b.shown) - (a.effect * 100 - a.shown)).slice(0, Math.max(0, left)).forEach((r) => { r.shown += 1; });
    const label = {
      hour: ["hour", `Pickup at ${String(f.hour).padStart(2, "0")}:00`],
      distance_km: ["distance", `${f.distance_km} km to travel`],
      parcel_weight_kg: ["weight", `${f.parcel_weight_kg} kg parcel`],
      raining: ["rain", f.raining ? "Raining" : "No rain"],
      driver: ["driver", f.driver_deliveries ? `Driver late ${fmt.pct(f.driver_late_rate, 0)} of the time` : "New driver"],
    };
    let sum = why.average;
    const steps = parts.map((r) => { const from = sum; sum += r.effect; return { ...r, from, to: sum }; });
    const hi = Math.max(why.average, res.p_late, ...steps.map((s) => s.to)) * 1.04;
    const bar = (a, b, cls) => `<span class="why-track"><i class="${cls}" style="left:${at(Math.min(a, b), 0, hi)};width:${at(Math.abs(b - a), 0, hi)}"></i></span>`;
    $("#why-title").textContent = `Why ${end}%?`;
    $("#why").innerHTML = `<div class="why-end"><span>Average delivery</span>${bar(0, why.average, "base")}<b>${start}%</b></div>`
      + steps.map((s) => `<div><span>${icon(label[s.reason][0])}${esc(label[s.reason][1])}</span>${bar(s.from, s.to, s.effect >= 0 ? "up" : "down")}<b class="${s.shown > 0 ? "up" : s.shown < 0 ? "down" : ""}">${s.shown > 0 ? "+" : s.shown < 0 ? "\u2212" : ""}${Math.abs(s.shown)}%</b></div>`).join("")
      + `<div class="why-end"><span>This delivery</span>${bar(0, res.p_late, "base")}<b>${end}%</b></div>`;
  }

  // The same delivery scored at all 24 hours. A preview on the server: nothing is logged.
  async function renderHours(payload, res) {
    const hours = await API.predictByHour(payload).catch(() => null);
    if (state.last !== res) return; // a newer score replaced this one
    $("#hours-box").hidden = !hours;
    if (!hours) return;
    const most = Math.max(...hours.map((h) => h.p_late), 0.4), now = res.features.hour;
    const clock = (h) => `${String(h).padStart(2, "0")}:00`;
    $("#hours").innerHTML = hours.map((h) => `<div class="${h.hour === now ? "now" : ""}" data-tip="${clock(h.hour)}, ${fmt.pct(h.p_late, 0)} chance late" tabindex="0">
      <span><i class="${esc(h.risk_band)}" data-anchor style="height:${at(h.p_late, 0, most)}"></i></span><small>${h.hour % 6 === 0 || h.hour === 23 ? clock(h.hour) : ""}</small></div>`).join("");
    const day = hours.filter((h) => h.hour >= 8 && h.hour <= 22);
    const best = day.reduce((a, b) => (b.p_late < a.p_late ? b : a));
    $("#hours-note").textContent = best.p_late < res.p_late - 0.02
      ? `Safest between 8:00 and 22:00 is ${clock(best.hour)}, with a ${fmt.pct(best.p_late, 0)} chance late.`
      : "This is already one of the safest hours to send it.";
  }

  // The real result of a delivery. The weekly retrain learns from these.
  function resultCell(r) {
    if (!r.delivery_id) return `<span class="muted small">needs an ID</span>`;
    const button = (late, text, cls = "") => `<button type="button" class="outcome ${cls}" data-delivery="${esc(r.delivery_id)}" data-late="${late}">${text}</button>`;
    if (r.late == null) return button(0, "On time") + button(1, "Late");
    return button(r.late ? 0 : 1, r.late ? "Was late" : "Was on time", r.late ? "known late" : "known");
  }

  function renderRecent() {
    const tb = $("#recent-table tbody");
    const rows = state.summary?.recent || [];
    $("#clear-recent").hidden = !rows.length;
    $("#recent-more").hidden = true;
    if (!rows.length) { tb.innerHTML = `<tr><td colspan="6" class="muted">No predictions yet</td></tr>`; return; }
    const shown = state.allRecent ? rows : rows.slice(0, 8);
    $("#recent-more").hidden = shown.length === rows.length;
    $("#recent-more").textContent = `Show ${rows.length - shown.length} more`;
    tb.innerHTML = shown.map((r) => `<tr>
      <td class="muted small num">${esc(fmt.day(r.predicted_at))}</td>
      <td class="num">${esc(r.delivery_id || "No ID")}<br><span class="muted small">${esc(r.driver_id)}</span></td>
      <td class="num"><span class="chance"><i class="${esc(r.risk_band)}" style="width:${(r.p_late * 100).toFixed(1)}%"></i></span>${fmt.pct(r.p_late, 0)}</td>
      <td><span class="pill band-${esc(r.risk_band)}">${esc(r.risk_band)}</span></td>
      <td class="num">${resultCell(r)}</td>
      <td><button type="button" class="row-remove" data-id="${esc(r.request_id)}" aria-label="Remove prediction for ${esc(r.delivery_id || r.driver_id)}" title="Remove">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg></button></td></tr>`).join("");
  }

  $("#recent-more").addEventListener("click", () => { state.allRecent = true; renderRecent(); });

  async function removePredictions(question, call) {
    if (!confirm(question)) return;
    try {
      const r = await call();
      toast(r.removed === 1 ? "Prediction removed" : `${r.removed} predictions removed`);
      state.summary = await API.summary();
      render("predict");
    } catch (e) { toast(e.message); }
  }
  $("#recent-table").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".row-remove");
    if (btn) removePredictions("Remove this prediction? It is deleted from the database and can't be undone.", () => API.removePrediction(btn.dataset.id));
  });
  $("#recent-table").addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".outcome");
    if (!btn) return;
    const { delivery, late } = btn.dataset, text = late === "1" ? "late" : "on time";
    if (btn.classList.contains("known") && !confirm(`Change ${delivery} to ${text}?`)) return;
    try {
      await API.recordResult(delivery, Number(late));
      toast(`${delivery} recorded as ${text}`);
      state.summary = await API.summary();
      render("predict");
    } catch (e) { toast(e.message); }
  });
  $("#clear-recent").addEventListener("click", () => removePredictions(
    `Remove all ${state.summary?.total ?? ""} stored predictions, not only the ones listed here? Live accuracy on the Monitoring page will be empty until new deliveries are scored. The weekly training will not be able to learn from them. This can't be undone.`,
    () => API.removeAllPredictions()));

  // ------------------------------------------------------------------ performance
  const scale = (ticks, lo, hi) => ticks.map(([v, text]) => `<i style="left:${at(v, lo, hi)}">${text}</i>`).join("");

  function renderPerformance() {
    const info = state.info, diag = state.diagnosis || [], ev = state.evaluation;
    if (info) {
      $("#kpi-version").textContent = `v${info.version}`;
      $("#kpi-auc").innerHTML = fmt.num(info.test_auc) + meter(info.test_auc, 0.5, 1, info.baseline_test_auc);
      $("#kpi-auc-sub").textContent = info.baseline_test_auc != null ? `${fmt.signed(info.test_auc - info.baseline_test_auc, 4)} against the baseline` : "";
      $("#kpi-auc-sub").className = "kpi-sub " + (info.test_auc >= info.baseline_test_auc ? "good" : "bad");
      $("#kpi-baseline").innerHTML = fmt.num(info.baseline_test_auc) + meter(info.baseline_test_auc, 0.5, 1);
      const parts = [["Trained on", "train"], ["Tuned on", "valid"], ["Tested on", "test"]].map(([name, key]) => {
        const r = info.date_ranges?.[key];
        if (!r) return "";
        const [a, b] = r.split(" to ").map((d) => new Date(d)), days = Math.round((b - a) / 864e5) + 1;
        return `<div class="${key}" style="flex-grow:${days}"><i></i><b>${name}</b><span>${esc(range(r))}</span><small>${days} days</small></div>`;
      });
      $("#periods").innerHTML = parts.join("");
      $("#kpi-test-range").textContent = range(info.date_ranges?.test);
      $("#kpi-train-range").textContent = `trained on ${range(info.date_ranges?.train)}`;
      $("#provenance").innerHTML = [
        ["Trained", fmt.time(info.trained_at)],
        ["Inputs", (info.features || []).map(featureName).join(", ")],
        ["Risk labels", `Low under ${fmt.pct(info.risk_bands?.low, 0)}, medium under ${fmt.pct(info.risk_bands?.medium, 0)}, high from there up`],
        ["Data fingerprint", info.data_sha256, true], ["Git commit", info.git_commit, true],
      ].map(([k, v, code]) => `<dt>${k}</dt><dd${code ? ' class="mono"' : ""}>${esc(v ?? "—")}</dd>`).join("");
    }

    $("#story").hidden = diag.length < 2;
    if (diag.length > 1) {
      [diag[0], diag[diag.length - 1]].forEach((r, i) => {
        $(`#story-off-${i}`).textContent = fmt.num(r.offline_auc);
        $(`#story-live-${i}`).textContent = fmt.num(r.live_auc);
      });
      Charts.slope($("#slope"), [["--high-mark", diag[0]], ["--low-mark", diag[diag.length - 1]]].map(([colour, r]) => ({ colour, from: r.offline_auc, to: r.live_auc })));
    }
    const [lo, hi] = [0.5, 0.9];
    $("#diag-scale").innerHTML = scale([0.5, 0.6, 0.7, 0.8, 0.9].map((v) => [v, v.toFixed(1)]), lo, hi);
    $("#diag-table tbody").innerHTML = diag.map((r, i) => {
      const [, name, note] = r.variant.match(/^(.*?)(?:\s*\((.*)\))?$/);
      const a = Math.min(r.offline_auc, r.live_auc), b = Math.max(r.offline_auc, r.live_auc);
      return `<tr class="${i === diag.length - 1 ? "highlight" : ""}">
        <td><b>${esc(name[0].toUpperCase() + name.slice(1))}</b>${note ? `<br><span class="muted small">${esc(note)}</span>` : ""}</td>
        <td><div class="track" tabindex="0" data-tip="Testing ${fmt.num(r.offline_auc)}, real ${fmt.num(r.live_auc)}">
          <i class="span" data-anchor style="left:${at(a, lo, hi)};right:calc(100% - ${at(b, lo, hi)})"></i>
          <i class="pt ring" style="left:${at(r.offline_auc, lo, hi)}"></i><i class="pt" style="left:${at(r.live_auc, lo, hi)}"></i></div></td>
        <td class="num">${fmt.num(r.offline_auc)}</td><td class="num"><b>${fmt.num(r.live_auc)}</b></td>
        <td class="num">${fmt.num(Math.abs(r.gap))}</td><td class="num">${fmt.pct(r.low_risk_late_rate)}</td></tr>`;
    }).join("") || `<tr><td colspan="6" class="muted">Run <code>make diagnose</code> to generate this table</td></tr>`;

    if (!ev) {
      for (const id of ["#plot-roc", "#plot-cal", "#plot-imp"]) $(id).innerHTML = `<p class="muted">Could not load this chart.</p>`;
      return;
    }
    const pct = (v) => fmt.pct(v, 0);
    Charts.diagonal($("#plot-roc"), ev.roc.map((r) => ({ x: r.fpr, y: r.tpr })), {
      ticks: [0, 0.25, 0.5, 0.75, 1], xLabel: "On-time parcels flagged by mistake", yLabel: "Late parcels caught",
      label: `ROC curve with AUC ${fmt.num(ev.auc)}`, tip: (p) => `Catches ${pct(p.y)} of late parcels, wrongly flags ${pct(p.x)} of on-time ones`,
    });
    const top = Math.ceil(Math.max(...ev.calibration.flatMap((c) => [c.predicted, c.observed])) * 5) / 5;
    Charts.diagonal($("#plot-cal"), ev.calibration.map((c) => ({ x: c.predicted, y: c.observed })), {
      max: top, ticks: Array.from({ length: Math.round(top * 5) + 1 }, (_, i) => i / 5), dots: true,
      xLabel: "Chance late the model gave", yLabel: "Share really late",
      label: "Calibration curve", tip: (p) => `Model said ${pct(p.x)}, ${pct(p.y)} were late`,
    });
    const most = Math.max(...ev.importance.map((r) => r.auc_drop), 0.001);
    $("#plot-imp").innerHTML = ev.importance.map((r) => `<div data-tip="AUC drops by ${fmt.num(r.auc_drop, 4)}" tabindex="0">
      <span>${icon(ICONS[r.feature] || "parcel")}${esc(featureName(r.feature))}</span><b>${fmt.num(Math.max(0, r.auc_drop))}</b>
      <i data-anchor style="width:${at(r.auc_drop, 0, most)}"></i></div>`).join("");
  }

  // ------------------------------------------------------------------ monitoring
  const VERDICT = { ok: "All clear", warn: "Worth a look", alert: "Needs attention" };

  function renderMonitoring() {
    const rep = state.monitoring?.error ? null : state.monitoring, sum = state.summary;
    const hero = $("#mon-banner"), alerts = rep?.alerts || [];
    const s = rep ? rep.status.toLowerCase() : "none";
    hero.className = "hero status-hero";
    $("#mon-title").innerHTML = `<i class="state ${esc(s)}"></i>${esc(rep ? VERDICT[s] || rep.status : "No report yet")}`;
    $("#mon-banner-text").textContent = rep
      ? `${count(rep.current_rows)} live deliveries compared with ${count(rep.reference_rows)} from testing, on model v${rep.model_version}.\nChecked ${fmt.time(rep.generated_at)}.`
      : "Run make monitor to check the live deliveries.";
    $("#alerts").innerHTML = alerts.map((a) => `<li><b>${esc(a.signal.replaceAll("_", " "))}</b> ${esc(a.message)}</li>`).join("");
    const badge = $("#nav-alert-badge");
    badge.hidden = !alerts.length;
    badge.textContent = alerts.length;

    const live = rep?.live_performance || sum?.live;
    const drift = rep?.feature_drift || [], bands = rep?.bands?.length ? rep.bands : sum?.live?.bands || [];
    $("#versus").hidden = !live;
    const diff = live?.test_auc == null ? null : live.auc - live.test_auc;
    const steady = diff == null || diff >= -0.05; // monitoring.live_auc_drop_alert in the config
    if (live) {
      $("#versus").innerHTML = Charts.arc(live.auc, { tick: live.test_auc, colour: steady ? "--low-mark" : "--high-mark", label: "AUC live" })
        + `<p>${diff == null ? "" : `<i></i>${fmt.num(live.test_auc)} in testing`}</p>`;
    }
    const stable = drift.filter((d) => d.status === "stable").length, low = bands.find((b) => b.band === "low");
    const checks = [];
    if (live && diff != null) checks.push([steady, steady ? "Accuracy is holding" : "Accuracy has dropped", `${fmt.num(Math.abs(diff))} ${diff >= 0 ? "above" : "below"} testing`]);
    if (drift.length) checks.push([stable === drift.length, stable === drift.length ? "Incoming data looks the same" : "Incoming data has changed", `${stable} of ${drift.length} inputs stable`]);
    if (low) checks.push([low.late_rate <= 0.15, low.late_rate <= 0.15 ? "Low risk really is low" : "Low risk is not low enough", `${fmt.pct(low.late_rate, 0)} arrived late, the limit is 15%`]);
    $("#checks").innerHTML = checks.map(([ok, title, note]) => `<li class="${ok ? "ok" : "bad"}">${icon(ok ? "check" : "cross")}<b>${title}</b><span>${note}</span></li>`).join("");

    $("#kpi-preds").innerHTML = sum ? count(sum.total ?? 0) + spark(sum.per_day || []) : "—";
    $("#kpi-outcomes").innerHTML = live ? count(live.rows) + (sum?.total ? meter(live.rows, 0, Math.max(sum.total, live.rows)) : "") : sum ? "0" : "—";
    const pd = rep?.prediction_drift;
    $("#kpi-mean-p").innerHTML = fmt.pct(pd?.current_mean) + meter(pd?.current_mean, 0, 0.5, pd?.reference_mean);
    $("#kpi-mean-p-sub").textContent = pd ? `${fmt.pct(pd.reference_mean)} in testing` : "";

    if (bands.length) {
      $("#band-chart").innerHTML = bands.map((b) => `<div class="band ${esc(b.band)}">
        <span class="band-name"><i></i>${esc(b.band[0].toUpperCase() + b.band.slice(1))} risk</span>
        <b>${fmt.pct(b.late_rate, 0)}</b>
        <span class="waffle" role="img" aria-label="${Math.round(b.late_rate * 100)} of every 100 were late">${Array.from({ length: 100 }, (_, i) => `<i${i < Math.round(b.late_rate * 100) ? ' class="on"' : ""}></i>`).join("")}</span>
        <span class="band-sub">${count(Math.round(b.deliveries * b.late_rate))} of ${count(b.deliveries)} were late</span></div>`).join("");
    }

    const days = (sum?.per_day || []).slice(-14);
    $("#volume-chart").classList.toggle("empty", !days.length);
    if (days.length) {
      const most = Math.max(...days.map((d) => d.volume));
      $("#volume-chart").innerHTML = days.map((d, i) => `<div data-tip="${esc(monthDay(d.day))}: ${count(d.volume)} predictions, average chance late ${fmt.pct(d.mean_p, 0)}" tabindex="0">
        <span class="col"><em>${d.volume === most || days.length < 8 ? count(d.volume) : ""}</em><i data-anchor style="height:${at(d.volume, 0, most)}"></i></span>
        <small>${days.length < 8 || i % Math.ceil(days.length / 5) === 0 ? esc(monthDay(d.day)) : ""}</small></div>`).join("");
    } else $("#volume-chart").innerHTML = `<p class="muted">No predictions yet.</p>`;

    const warn = 0.1, bad = 0.25, hi = Math.max(0.35, ...drift.map((d) => d.psi * 1.1)); // psi_warn / psi_alert in the config
    if (drift.length) {
      $("#drift-table").innerHTML = drift.map((d) => `<div class="input" data-tip="PSI ${fmt.num(d.psi, 4)}, KS p-value ${d.ks_p < 0.001 ? "under 0.001" : fmt.num(d.ks_p)}" tabindex="0">
        <div class="input-head">${icon(ICONS[d.feature] || "parcel")}<b>${esc(featureName(d.feature))}</b><span class="pill ${esc(d.status)}">${esc(d.status)}</span></div>
        <div class="input-nums"><span><b>${esc(featureAvg(d.feature, d.current_mean))}</b>live average</span><span><b>${esc(featureAvg(d.feature, d.reference_mean))}</b>in testing</span></div>
        <div class="zones" style="--a:${at(warn, 0, hi)};--b:${at(bad, 0, hi)}"><i class="${esc(d.status)}" data-anchor style="left:${at(d.psi, 0, hi)}"></i></div>
        <small>Change score ${fmt.num(d.psi)}</small></div>`).join("");
    }
  }

  // ------------------------------------------------------------------ history
  /* The gate logs each rule as text (shipsafe.promote). Say the ones that decided it in plain words;
     anything unrecognised is shown as logged. */
  function explainGate(m) {
    const promoted = m.gate_decision === "promoted";
    const parts = (m.gate_reason || "").replace(/^(refused|promoted): /, "").split("; ").filter(Boolean);
    const said = parts.map((text) => {
      let r = text.match(/^candidate AUC \S+ vs (baseline|production v(\S+)) \S+ \(gain (\S+), need >= (\S+)\)/);
      if (r) {
        const rival = r[2] ? `v${r[2]}` : "the simple baseline", gain = Number(r[3]), need = Number(r[4]);
        if (gain >= need) return promoted ? `Beat ${rival} by ${fmt.num(gain, 4)}.` : "";
        if (gain < 0) return `Worse than ${rival} by ${fmt.num(-gain)}.`;
        return gain === 0 ? `No better than ${rival}. It needed ${fmt.num(need)} more.` : `Only ${fmt.num(gain, 4)} better than ${rival}. It needed ${fmt.num(need)}.`;
      }
      r = text.match(/^candidate Brier \S+ vs production \S+ \(delta (\S+), allowed <= (\S+)\)/);
      if (r) return Number(r[1]) > Number(r[2]) ? "Its percentages are less accurate too." : "";
      if (text.startsWith("no production model yet")) return "It was the first model to go live.";
      if (text === "baseline is the bar") return "";
      return text;
    }).filter(Boolean);
    return said.join(" ") || "No gate decision was logged.";
  }

  function renderHistory() {
    const models = state.models || [];
    const prod = models.find((m) => m.alias === "production");
    const prev = models.find((m) => m.alias === "previous");
    $("#rollback-btn").hidden = !prev;
    if (prev) $("#rollback-btn").textContent = `Roll back to v${prev.version}`;
    $("#live-version").textContent = prod ? `v${prod.version}` : "None";
    $("#live-arc").innerHTML = prod?.test_auc != null ? Charts.arc(prod.test_auc, { tick: prod.baseline_test_auc, label: "AUC in testing" }) : "";
    const refused = models.filter((m) => m.gate_decision === "refused").length;
    $("#history-note").textContent = prod
      ? `The line marks the baseline, ${fmt.num(prod.baseline_test_auc)}. The gate has refused ${refused} of ${models.length} versions.`
      : "No model is live yet. Run make train.";

    const scored = models.filter((m) => m.test_auc != null).sort((a, b) => a.version - b.version).slice(-12);
    const base = prod?.baseline_test_auc ?? scored.at(-1)?.baseline_test_auc;
    if (scored.length) {
      const all = scored.map((m) => m.test_auc).concat(base ?? []);
      const lo = Math.floor(Math.min(...all) * 10 - 0.2) / 10, hi = Math.ceil(Math.max(...all) * 10 + 0.2) / 10;
      const ticks = Array.from({ length: Math.round((hi - lo) * 10) + 1 }, (_, i) => lo + i / 10);
      $("#version-chart").innerHTML = `<div class="dots-plot">
        ${ticks.map((t) => `<i class="rule" style="bottom:${at(t, lo, hi)}"><small>${t.toFixed(1)}</small></i>`).join("")}
        ${base != null ? `<i class="pass" style="top:0;bottom:${at(base, lo, hi)}"></i><i class="rule bar-line" style="bottom:${at(base, lo, hi)}"><small>baseline ${fmt.num(base)}</small></i>` : ""}
        ${scored.map((m) => `<div class="slot" tabindex="0" data-tip="v${esc(m.version)}: AUC ${fmt.num(m.test_auc)}, ${esc(m.gate_decision || "no gate")}">
          <i class="node ${m.gate_decision === "promoted" ? "yes" : "no"}" data-anchor style="bottom:${at(m.test_auc, lo, hi)}">${icon(m.gate_decision === "promoted" ? "check" : "cross")}<em>${fmt.num(m.test_auc)}</em></i><small>v${esc(m.version)}</small></div>`).join("")}</div>`;
    } else $("#version-chart").innerHTML = `<p class="muted">No scored versions yet.</p>`;

    $("#timeline").innerHTML = models.map((m) => `
      <div class="version ${esc(m.alias)}">
        <i class="node ${m.gate_decision === "promoted" ? "yes" : "no"}">${icon(m.gate_decision === "promoted" ? "check" : "cross")}</i>
        <div class="vnum">v${esc(m.version)}</div>
        <div>
          <span class="pill ${m.alias ? esc(m.alias) : esc(m.gate_decision)}">${m.alias === "production" ? "Live now" : esc(m.alias || m.gate_decision || "no gate")}</span>
          <p class="vreason">${esc(explainGate(m))}</p>
          <details><summary>${esc(fmt.time(m.created_at))}</summary>
            <dl class="dl">
              <dt>Trained on</dt><dd>${esc(range(m.train_date_range))}</dd>
              <dt>Tested on</dt><dd>${esc(range(m.test_date_range))}</dd>
              <dt>Gate log</dt><dd>${esc(m.gate_reason || "—")}</dd>
              <dt>Data fingerprint</dt><dd class="mono">${esc(fmt.short(m.data_sha256))}</dd>
              <dt>Git commit</dt><dd class="mono">${esc(m.git_commit || "—")}</dd>
            </dl></details>
        </div>
        <div class="vauc"><b>${fmt.num(m.test_auc)}</b>${meter(m.test_auc, 0.5, 1, m.baseline_test_auc)}<span class="muted small">baseline ${fmt.num(m.baseline_test_auc)}</span></div>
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

  // ------------------------------------------------------------------ pipeline
  /* The MLOps cycle as a road with eight stops. Each stop has a live fact, what happens there,
     the details behind the fact, and the tool that does it. Nothing is hard-coded as "passed". */
  const when = (iso) => new Date(iso).toLocaleString("en", { timeZone: "Asia/Karachi", weekday: "long", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
  const aboutLive = (p) => !!p.monitoring && p.monitoring.model_version === p.live?.version; // a report can be older than the live model
  const STOPS = [
    { id: "data", icon: "shield", name: "Check data", tool: "Pandera",
      what: "Every row is checked before training: the right columns, real driver IDs, sensible distances and weights. Bad data stops the run.",
      fact: (p) => p.data.passed ? `${count(p.data.rows)} rows passed` : "Data was rejected", mark: (p) => p.data.passed ? "ok" : "alert",
      rows: (p) => [["Deliveries checked", count(p.data.rows)], ["Columns with rules", p.data.columns], ["Drivers", count(p.data.drivers)], ["Period", `${monthDay(p.data.first_day)} to ${monthDay(p.data.last_day)}`]] },
    { id: "features", icon: "layers", name: "Build features", tool: "Pandas",
      what: "Raw deliveries become the inputs the model reads. Training and live predictions run the same code, so the model never sees two different versions of the truth.",
      fact: (p) => `${p.features.length} inputs`, mark: () => "",
      chips: (p) => p.features },
    { id: "train", icon: "train", name: "Train", tool: "scikit-learn and MLflow",
      what: "A gradient boosting model learns from older deliveries and is tested on newer ones. MLflow keeps the settings, scores and files of every run.",
      fact: (p) => `${p.training.versions} version${p.training.versions === 1 ? "" : "s"} so far`, mark: () => "",
      rows: (p) => p.training.latest && [["Newest version", `v${p.training.latest.version}`], ["Trained", fmt.time(p.training.latest.created_at)], ["Learned from", range(p.training.latest.train_date_range)], ["Tested on", range(p.training.latest.test_date_range)], ["AUC in testing", fmt.num(p.training.latest.test_auc)]] },
    { id: "gate", icon: "gate", name: "Pass the gate", tool: "MLflow registry", page: "history",
      what: "A new model goes live only if it beats both a simple baseline and the model already serving. Otherwise it is refused and nothing changes for customers.",
      fact: (p) => `${p.gate.promoted} let in, ${p.gate.refused} refused`, mark: () => "",
      rows: (p) => p.gate.latest && [["Last decision", `v${p.gate.latest.version} ${p.gate.latest.gate_decision}`], ["Why", explainGate(p.gate.latest)], ["AUC it must add", `at least ${p.gate.min_gain}`]] },
    { id: "serve", icon: "live", name: "Go live", tool: "FastAPI and Docker", page: "predict",
      what: "The approved model answers requests from the website and the dispatch app. Every prediction is saved so it can be checked later.",
      fact: (p) => p.live ? `v${p.live.version} is serving` : "No live model", mark: (p) => p.live?.loaded ? "ok" : "alert",
      rows: (p) => p.live && [["Live version", `v${p.live.version}`], ["AUC in testing", fmt.num(p.live.test_auc)], ["Predictions saved", count(p.predictions)]] },
    { id: "monitor", icon: "pulse", name: "Monitor", tool: "Our drift and accuracy checks", page: "monitoring",
      what: "The live model is watched for two things: incoming data that no longer looks like the training data, and accuracy that falls on real deliveries.",
      fact: (p) => !p.monitoring ? "No report yet" : !aboutLive(p) ? `Last report was for v${p.monitoring.model_version}` : p.monitoring.healthy ? "All healthy" : `${p.monitoring.alerts} alert${p.monitoring.alerts === 1 ? "" : "s"}`,
      mark: (p) => !aboutLive(p) ? "" : p.monitoring.healthy ? "ok" : "alert",
      rows: (p) => p.monitoring && [["AUC on real deliveries", fmt.num(p.monitoring.live_auc)], ["Inputs unchanged", `${p.monitoring.stable_inputs} of ${p.monitoring.inputs}`], ["Version checked", `v${p.monitoring.model_version}`], ["Last checked", fmt.time(p.monitoring.created_at)]] },
    { id: "results", icon: "result", name: "Record results", tool: (p) => p.database, page: "predict",
      what: "When a parcel arrives, its real result is saved next to the prediction. That shows how good the model really is and becomes new training data.",
      fact: (p) => `${count(p.results.recorded)} recorded`, mark: (p) => p.results.recorded >= p.results.needed ? "ok" : "",
      rows: (p) => [["Results recorded", count(p.results.recorded)], ["Needed for retraining", count(p.results.needed)]],
      extra: (p) => `<div class="fill">${meter(p.results.recorded, 0, p.results.needed)}<small>${p.results.recorded >= p.results.needed ? "Enough to be used in the next retraining" : `${count(p.results.needed - p.results.recorded)} more before they are used`}</small></div>` },
    { id: "retrain", icon: "repeat", name: "Retrain", tool: "Prefect",
      what: "Once a week the cycle starts again by itself with the new results. The new model still has to pass the gate.",
      fact: (p) => `Next: ${new Date(p.retraining.next_run).toLocaleDateString("en", { timeZone: "Asia/Karachi", weekday: "short", day: "numeric", month: "short" })}`, mark: () => "",
      rows: (p) => [["Next run", when(p.retraining.next_run)], ["Time zone", "Karachi"], ["Runs when", "the Prefect scheduler is on"]] },
  ];
  const loop = $("#loop"), cargo = $("#cargo"), still = matchMedia("(prefers-reduced-motion: reduce)");
  let stop = 0, road = null, tour = null, wrapTimer;

  STOPS.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "station"; b.style.gridArea = `s${i + 1}`;
    b.innerHTML = `<span class="disc">${icon(s.icon)}<em hidden></em></span><span class="station-text"><b>${i + 1}. ${s.name}</b><small>—</small></span>`;
    b.addEventListener("click", () => { endTour(); goTo(i); });
    loop.append(b);
  });
  const stations = $$(".station", loop);

  /* Draw the road through the middle of the discs and remember how far along it each stop is. */
  function layRoad() {
    const box = loop.getBoundingClientRect();
    if (!box.width) return;
    const pts = stations.map((el) => { const r = $(".disc", el).getBoundingClientRect(); return [r.left + r.width / 2 - box.left, r.top + r.height / 2 - box.top]; });
    const [x1, y1] = pts[0], yb = pts[7][1];
    if (Math.abs(pts[1][1] - y1) > 5) { // phone: one straight road down
      road = { d: `M${x1} ${y1}V${yb}`, at: pts.map((p) => p[1] - y1), total: yb - y1, closed: false };
    } else {
      const r = 44, L = 9, R = box.width - 9, side = yb - y1 - 2 * r, bend = Math.PI * r / 2;
      const across = R - r - x1, turned = across + 2 * bend + side;
      road = {
        d: `M${x1} ${y1}H${R - r}a${r} ${r} 0 0 1 ${r} ${r}v${side}a${r} ${r} 0 0 1 ${-r} ${r}H${L + r}a${r} ${r} 0 0 1 ${-r} ${-r}v${-side}a${r} ${r} 0 0 1 ${r} ${-r}H${x1}`,
        at: pts.map((p, i) => i < 4 ? p[0] - x1 : turned + (R - r - p[0])),
        total: turned + (R - L - 2 * r) + 2 * bend + side + (x1 - L - r), closed: true,
      };
    }
    $$("#track path").forEach((p) => p.setAttribute("d", road.d));
    cargo.style.offsetPath = `path("${road.d}")`;
    drive(road.at[stop], false);
  }
  function drive(dist, animate) {
    loop.classList.toggle("jump", !animate);
    cargo.style.offsetDistance = `${dist}px`;
    const done = $("#track .done");
    done.style.strokeDasharray = `${road.total} ${road.total + 10}`;
    done.style.strokeDashoffset = `${road.total - dist}`;
    if (!animate) loop.getBoundingClientRect(); // apply the jump before the next move
  }
  function goTo(i) {
    const lap = stop === STOPS.length - 1 && i === 0 && road?.closed;
    clearTimeout(wrapTimer);
    stop = i;
    if (road) {
      drive(lap ? road.total : road.at[i], !still.matches);
      if (lap) wrapTimer = setTimeout(() => drive(0, false), 1450);
    }
    renderStop();
  }

  function renderStop() {
    const p = state.pipeline, s = STOPS[stop];
    stations.forEach((el, i) => { el.classList.toggle("here", i === stop); el.setAttribute("aria-pressed", i === stop); });
    if (!p) return;
    const rows = s.rows?.(p) || [];
    $("#stop").innerHTML = `<div class="stop-about">
        <h2>${stop + 1}. ${s.name}</h2><p>${s.what}</p>
        <p class="stop-tool"><span class="muted">Done with</span> <b>${esc(typeof s.tool === "function" ? s.tool(p) : s.tool)}</b></p>
        ${s.page ? `<a class="btn" href="#${s.page}">Open the ${{ predict: "Predict", monitoring: "Monitoring", history: "Model history" }[s.page]} page</a>` : ""}
      </div>
      <div class="stop-facts">${s.chips ? `<ul class="feature-chips">${s.chips(p).map((f) => `<li>${icon(ICONS[f] || "parcel")}${esc(featureName(f))}</li>`).join("")}</ul>` : ""}
        ${rows.length ? `<dl class="dl">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` : s.chips ? "" : `<p class="muted">Nothing here yet.</p>`}${s.extra ? s.extra(p) : ""}</div>`;
  }

  function renderPipeline() {
    const p = state.pipeline;
    if (p) {
      stations.forEach((el, i) => {
        const mark = STOPS[i].mark(p), em = $("em", el);
        $("small", el).textContent = STOPS[i].fact(p);
        em.hidden = !mark; em.className = mark;
        em.innerHTML = mark ? icon(mark === "ok" ? "check" : "cross") + `<span class="sr-only">${mark === "ok" ? "Healthy" : "Needs attention"}</span>` : "";
      });
      $("#hub-state").className = `state ${p.live?.loaded ? "ok" : "alert"}`;
      $("#hub-label").textContent = p.live ? "Live model" : "No live model";
      $("#hub-version").textContent = p.live ? `v${p.live.version}` : "None";
      const real = aboutLive(p) ? p.monitoring.live_auc : null;
      $("#hub-text").textContent = !p.live ? "Train a first model to start the cycle."
        : real != null ? `Scored ${fmt.num(p.live.test_auc)} in testing and ${fmt.num(real)} on real deliveries.` : `Scored ${fmt.num(p.live.test_auc)} in testing.`;
      const guards = [
        ["undo", "Rollback", p.previous_version ? `v${p.previous_version} is kept ready. One click puts it back.` : "The replaced model is kept after the first promotion."],
        ["layers", "Everything is traceable", "Each version records its data, code commit, settings and gate decision."],
        ["code", "CI/CD on every push", "GitHub Actions runs the tests and a full training, then builds the Docker image."],
        ["pulse", "Alerts", "Drift or falling accuracy raises an alert on the Monitoring page."],
      ];
      $("#guards").innerHTML = guards.map(([i, name, text]) => `<div>${icon(i)}<b>${name}</b><p>${esc(text)}</p></div>`).join("");
    } else $("#hub-label").textContent = "Could not load";
    renderStop();
    layRoad();
  }

  const tourBtn = $("#tour-btn");
  const tourLabel = () => { tourBtn.innerHTML = tour ? `${icon("pause")}Stop` : `${icon("play")}Walk through it`; };
  function endTour() { clearInterval(tour); tour = null; tourLabel(); }
  tourBtn.addEventListener("click", () => {
    if (tour) { endTour(); return; }
    let seen = 0;
    goTo(0);
    tour = setInterval(() => {
      if (++seen >= STOPS.length) { goTo(0); endTour(); return; } // the last move closes the loop
      goTo(seen);
    }, 5000);
    tourLabel();
  });
  tourLabel();
  document.addEventListener("keydown", (e) => {
    if (currentView() !== "pipeline" || appShell.hidden || e.altKey || e.ctrlKey || e.metaKey) return;
    const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (move) { e.preventDefault(); endTour(); goTo((stop + move + STOPS.length) % STOPS.length); }
  });

  // ------------------------------------------------------------------ auth
  const loginView = $("#login");
  const appShell = $(".shell");
  let authEnabled = false;
  // The street behind the sign-in form follows the real time in Karachi; ?hour=22 previews another hour.
  const hourParam = new URLSearchParams(location.search).get("hour");
  const karachiHour = hourParam !== null ? Number(hourParam) : new Date(Date.now() + 5 * 3600 * 1000).getUTCHours();
  loginView.dataset.sky = karachiHour < 6 || karachiHour >= 19 ? "night" : "day";

  function showLogin(message) {
    appShell.hidden = true;
    loginView.classList.remove("away");
    loginView.hidden = false;
    const err = $("#login-error");
    err.hidden = !message;
    err.textContent = message || "";
    setTimeout(() => $("#login-username").focus(), 50);
  }
  function showApp(username) {
    loginView.hidden = true;
    appShell.hidden = false;
    $("#sidebar-user").textContent = authEnabled ? `Signed in as ${username}` : "No admin password set";
    $("#logout-btn").hidden = !authEnabled;
    start();
  }
  $("#login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const btn = $("#login-btn");
    btn.disabled = true;
    btn.classList.add("loading");
    try {
      const r = await API.login($("#login-username").value.trim(), $("#login-password").value);
      API.setToken(r.access_token);
      $("#login-password").value = "";
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
        loginView.classList.add("away"); // the rider sets off
        await new Promise((done) => setTimeout(done, 520));
      }
      showApp(r.username);
    } catch (e) {
      showLogin(e.status === 401 ? "Invalid username or password." : e.message);
    } finally { btn.disabled = false; btn.classList.remove("loading"); }
  });
  $("#toggle-password").addEventListener("click", () => {
    const pw = $("#login-password"), on = pw.type === "password";
    pw.type = on ? "text" : "password";
    $("#toggle-password").classList.toggle("on", on);
    $("#toggle-password").title = on ? "Hide password" : "Show password";
    pw.focus();
  });
  $("#logout-btn").addEventListener("click", () => { API.setToken(null); showLogin(); });
  API.onUnauthorized(() => showLogin("Your session expired. Please sign in again."));

  let started = false;
  function start() {
    if (started) { showView(currentView()); return; }
    started = true;
    checkHealth();
    setInterval(checkHealth, 30000);
    askWeather();
    showView(currentView());
    document.fonts?.ready.then(() => render(currentView())); // canvas text needs the web font
    // ?demo=1 scores the pre-filled delivery on load (screenshots, presentations)
    if (new URLSearchParams(location.search).get("demo") && currentView() === "predict") {
      form.time.value = "18:00";
      updateUtcPreview();
      form.requestSubmit();
    }
  }

  // ------------------------------------------------------------------ boot
  (async () => {
    try {
      const s = await API.authStatus();
      authEnabled = !!s.auth_enabled;
      const tools = s.tools || {};
      for (const [key, url] of Object.entries(tools)) {
        const el = $(`#tool-${key}`);
        if (el) { el.href = url; el.hidden = false; }
      }
      $("#nav-tools").hidden = Object.keys(tools).length === 0;
      $("#login-username").value = s.username || "admin";
    } catch (_) {
      authEnabled = false;
    }
    if (!authEnabled) { showApp("anonymous"); return; }
    if (API.token) {
      try { const me = await API.me(); showApp(me.username); return; } catch (_) { API.setToken(null); }
    }
    showLogin();
  })();
})();
