/* Small canvas charts, no dependencies. Colours come from CSS tokens so they follow the theme. */

const Charts = (() => {
  function token(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function setup(canvas, cssHeight) {
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || canvas.parentElement.clientWidth || 600;
    const height = cssHeight || canvas.height || 240;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = "12px " + token("--sans");
    return { ctx, width, height };
  }

  /* Semi-circular risk gauge, animated up to the value. The arc takes the risk band's colour
     and is split at the 15% and 35% thresholds. The number is DOM text below the arc. */
  const gaugeAnim = new WeakMap();
  function gauge(canvas, p, band) {
    const prev = gaugeAnim.get(canvas);
    if (prev && prev.raf) cancelAnimationFrame(prev.raf);
    const from = prev ? prev.value : 0;
    const start = performance.now(), dur = 900;
    const ease = (t) => 1 - Math.pow(1 - t, 3);
    const step = (now) => {
      const t = Math.min(1, (now - start) / dur);
      const v = from + (p - from) * ease(t);
      drawGauge(canvas, v, band);
      const raf = t < 1 ? requestAnimationFrame(step) : null;
      gaugeAnim.set(canvas, { value: v, raf });
    };
    step(start);
  }

  function drawGauge(canvas, v, band) {
    const { ctx, width, height } = setup(canvas, 206);
    const cx = width / 2, cy = height - 26, r = Math.min(width / 2 - 34, 144);
    const ang = (f) => Math.PI + f * Math.PI;              // left -> right over the top
    const gap = 0.028;          // gap between band segments, in radians
    const arc = (a, b, colour) => {
      ctx.strokeStyle = colour; ctx.beginPath(); ctx.arc(cx, cy, r, a, b); ctx.stroke();
    };
    const track = token("--surface-3"), fill = token(`--${band}-mark`);
    ctx.lineWidth = 12;
    for (const [a, b] of [[0, 0.15], [0.15, 0.35], [0.35, 1]]) {
      const start = ang(a) + (a ? gap : 0), stop = ang(b) - (b < 1 ? gap : 0), end = Math.min(stop, ang(v));
      arc(start, stop, track);
      if (end > start) arc(start, end, fill);
    }
    ctx.font = "500 13px " + token("--sans"); ctx.fillStyle = token("--text-muted");
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const f of [0.15, 0.35]) {
      ctx.fillText(Math.round(f * 100) + "%", cx + Math.cos(ang(f)) * (r + 27), cy + Math.sin(ang(f)) * (r + 24));
    }
    ctx.fillText("0%", cx - r, cy + 16);
    ctx.fillText("100%", cx + r, cy + 16);
  }

  /* Square-ish line chart with a dashed diagonal, as SVG. Hover or drag shows the nearest point.
     points: [{x, y}], both in 0..max; tip(point) returns the tooltip text. */
  function diagonal(el, points, { max = 1, ticks, xLabel, yLabel, tip, dots = false, label }) {
    const w = el.clientWidth;
    if (!w) return;
    const h = 270, left = 40, right = 10, top = 10, bottom = 44;
    const X = (v) => left + (v / max) * (w - left - right), Y = (v) => h - bottom - (v / max) * (h - top - bottom);
    const pct = (v) => Math.round(v * 100) + "%";
    const path = points.map((p, i) => `${i ? "L" : "M"}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join("");
    el.innerHTML = `<svg width="${w}" height="${h}" role="img" aria-label="${label}">
      ${ticks.map((t) => `<path class="grid" d="M${left} ${Y(t)}H${w - right}"/><text x="${left - 8}" y="${Y(t) + 4}" text-anchor="end">${pct(t)}</text>
        <text x="${X(t)}" y="${h - bottom + 18}" text-anchor="${t === max ? "end" : "middle"}">${pct(t)}</text>`).join("")}
      ${dots ? "" : `<path class="area" d="${path}L${X(max)} ${Y(0)}Z"/>`}
      <path class="ref" d="M${X(0)} ${Y(0)}L${X(max)} ${Y(max)}"/>
      <path class="line" d="${path}"/>
      ${dots ? points.map((p) => `<circle class="mark" cx="${X(p.x)}" cy="${Y(p.y)}" r="5"/>`).join("") : ""}
      <circle class="mark cursor" r="6" hidden/>
      <text class="axis" x="${left}" y="${h - 4}">${xLabel}</text>
      <text class="axis" x="${left + 6}" y="${top + 12}">${yLabel}</text></svg>`;
    const svg = el.firstElementChild, cursor = el.querySelector(".cursor");
    svg.addEventListener("pointermove", (ev) => {
      const box = svg.getBoundingClientRect(), mx = ev.clientX - box.left, my = ev.clientY - box.top;
      const dist = (p) => Math.hypot(X(p.x) - mx, Y(p.y) - my);
      const near = points.reduce((a, b) => (dist(b) < dist(a) ? b : a));
      cursor.removeAttribute("hidden");
      cursor.setAttribute("cx", X(near.x)); cursor.setAttribute("cy", Y(near.y));
      showTip(tip(near), box.left + X(near.x), box.top + Y(near.y));
    });
    svg.addEventListener("pointerleave", () => { cursor.setAttribute("hidden", ""); hideTip(); });
  }

  /* Half-circle meter for one AUC. tick marks the score it is compared with. Returns markup. */
  function arc(value, { lo = 0.5, hi = 1, tick, colour = "--series", label = "" } = {}) {
    const f = (v) => Math.max(0, Math.min(1, (v - lo) / (hi - lo))), L = Math.PI * 80;
    const a = Math.PI * (1 - f(tick ?? lo)), pt = (r) => `${100 + Math.cos(a) * r} ${100 - Math.sin(a) * r}`;
    return `<svg class="arc" viewBox="0 0 200 122" role="img" aria-label="${label} ${value.toFixed(3)}">
      <path class="arc-track" d="M20 100a80 80 0 0 1 160 0"/>
      <path class="arc-fill" d="M20 100a80 80 0 0 1 160 0" style="stroke:var(${colour})" stroke-dasharray="${f(value) * L} 999"/>
      ${tick == null ? "" : `<path class="arc-tick" d="M${pt(67)}L${pt(93)}"/>`}
      <text class="arc-value" x="100" y="92">${value.toFixed(3)}</text><text x="100" y="114">${label}</text>
      <text x="20" y="119">${lo}</text><text x="180" y="119">${hi.toFixed(1)}</text></svg>`;
  }

  /* Testing on the left, real use on the right, one line per model. rows: [{from, to, colour, name}] */
  function slope(el, rows) {
    const w = el.clientWidth;
    if (!w) return;
    const h = 250, left = 62, right = 62, top = 40, bottom = 22, lo = 0.5, hi = 0.88;
    const Y = (v) => h - bottom - ((v - lo) / (hi - lo)) * (h - top - bottom), x2 = w - right, first = rows[0];
    const curve = (a, b) => `M${left} ${Y(a)}C${w * 0.5} ${Y(a)} ${w * 0.5} ${Y(b)} ${x2} ${Y(b)}`;
    el.innerHTML = `<svg width="${w}" height="${h}" role="img" aria-label="AUC in testing and in real use, before and after the fixes">
      <text x="${left}" y="14" text-anchor="middle">Testing</text><text x="${x2}" y="14" text-anchor="middle">Real use</text>
      <path class="grid" d="M${left} 26V${h - bottom + 8}M${x2} 26V${h - bottom + 8}"/>
      <path class="lost" d="${curve(first.from, first.to)}V${Y(first.from)}H${left}Z"/>
      <path class="ref" d="M${left} ${Y(first.from)}H${x2}"/>
      ${rows.map((r) => `<path class="slope-line" style="stroke:var(${r.colour})" d="${curve(r.from, r.to)}"/>
        ${[[left, r.from, "end", -14], [x2, r.to, "start", 14]].map(([x, v, anchor, dx]) => `<circle cx="${x}" cy="${Y(v)}" r="6" style="fill:var(${r.colour})"/>
          <text class="slope-value" x="${x + dx}" y="${Y(v) + 5}" text-anchor="${anchor}">${v.toFixed(3)}</text>`).join("")}`).join("")}
      <text class="slope-note" x="${x2 - 14}" y="${Y(first.from) + 22}" text-anchor="end">${(first.from - first.to).toFixed(3)} lost</text></svg>`;
  }

  /* One tooltip for every chart: any element with data-tip gets it on hover and keyboard focus. */
  const tipEl = document.createElement("div");
  tipEl.className = "tip"; tipEl.hidden = true;
  document.body.append(tipEl);
  function showTip(text, x, y) {
    tipEl.textContent = text; tipEl.hidden = false;
    const half = tipEl.offsetWidth / 2 + 8;
    tipEl.style.left = Math.max(half, Math.min(innerWidth - half, x)) + "px";
    tipEl.style.top = Math.max(y - 12, tipEl.offsetHeight + 8) + "px";
  }
  function hideTip() { tipEl.hidden = true; }
  function fromMark(ev) {
    const el = ev.target.closest?.("[data-tip]");
    if (!el) return;
    const b = (el.querySelector("[data-anchor]") || el).getBoundingClientRect();
    showTip(el.dataset.tip, b.left + b.width / 2, b.top);
  }
  for (const [on, off] of [["pointerover", "pointerout"], ["focusin", "focusout"]]) {
    document.addEventListener(on, fromMark);
    document.addEventListener(off, (ev) => { if (ev.target.closest?.("[data-tip]")) hideTip(); });
  }
  addEventListener("scroll", hideTip, { passive: true });

  return { gauge, diagonal, arc, slope, token };
})();
