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

  /* Semi-circular gauge for a probability. */
  function gauge(canvas, p, band) {
    const { ctx, width, height } = setup(canvas, 150);
    const cx = width / 2, cy = height - 10, r = Math.min(width / 2 - 10, 120);
    const bands = [[0, 0.15, token("--low")], [0.15, 0.35, token("--medium")], [0.35, 1, token("--high")]];
    ctx.lineWidth = 18;
    ctx.lineCap = "butt";
    for (const [a, b, colour] of bands) {
      ctx.beginPath();
      ctx.strokeStyle = colour;
      ctx.globalAlpha = 0.25;
      ctx.arc(cx, cy, r, Math.PI + a * Math.PI, Math.PI + b * Math.PI);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const colour = { low: token("--low"), medium: token("--medium"), high: token("--high") }[band];
    ctx.beginPath();
    ctx.strokeStyle = colour;
    ctx.arc(cx, cy, r, Math.PI, Math.PI + Math.max(0.005, p) * Math.PI);
    ctx.stroke();
    // needle
    const ang = Math.PI + p * Math.PI;
    ctx.beginPath();
    ctx.strokeStyle = token("--text");
    ctx.lineWidth = 2.5;
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(ang) * (r - 22), cy + Math.sin(ang) * (r - 22));
    ctx.stroke();
    ctx.beginPath();
    ctx.fillStyle = token("--text");
    ctx.arc(cx, cy, 4, 0, 2 * Math.PI);
    ctx.fill();
    // ticks
    ctx.fillStyle = token("--text-muted");
    ctx.textAlign = "center";
    for (const t of [0, 0.15, 0.35, 1]) {
      const a = Math.PI + t * Math.PI;
      ctx.fillText(Math.round(t * 100) + "%", cx + Math.cos(a) * (r + 22), cy + Math.sin(a) * (r + 22) + 4);
    }
  }

  /* Horizontal bars with optional threshold lines. series: [{label, value, colour}] */
  function hbar(canvas, series, { max, thresholds = [], format = (v) => v.toFixed(3), height } = {}) {
    const { ctx, width, height: h } = setup(canvas, height || Math.max(120, series.length * 34 + 20));
    const labelW = 120, left = labelW + 10, right = 60;
    const plotW = width - left - right;
    const m = max || Math.max(...series.map((s) => s.value), ...thresholds.map((t) => t.value)) * 1.15 || 1;
    const rowH = (h - 10) / series.length;
    series.forEach((s, i) => {
      const y = 5 + i * rowH;
      ctx.fillStyle = token("--text");
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(s.label, labelW, y + rowH / 2);
      ctx.fillStyle = token("--surface-2");
      roundRect(ctx, left, y + rowH * 0.2, plotW, rowH * 0.6, 5);
      ctx.fill();
      ctx.fillStyle = s.colour;
      roundRect(ctx, left, y + rowH * 0.2, Math.max(2, (s.value / m) * plotW), rowH * 0.6, 5);
      ctx.fill();
      ctx.fillStyle = token("--text-muted");
      ctx.textAlign = "left";
      ctx.fillText(format(s.value), left + (s.value / m) * plotW + 6, y + rowH / 2);
    });
    for (const t of thresholds) {
      const x = left + (t.value / m) * plotW;
      ctx.strokeStyle = token("--text-muted");
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(x, 2); ctx.lineTo(x, h - 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = token("--text-muted");
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(t.label, x, h - 12);
    }
  }

  /* Vertical bars. series: [{label, value, colour}], optional yFormat. */
  function vbar(canvas, series, { yFormat, height, max } = {}) {
    yFormat = yFormat || ((v) => (v >= 10 ? Math.round(v) : Number(v.toFixed(2))));
    const { ctx, width, height: h } = setup(canvas, height || 240);
    const left = 44, bottom = 28, top = 10, right = 10;
    const plotW = width - left - right, plotH = h - top - bottom;
    const m = max || Math.max(...series.map((s) => s.value)) * 1.15 || 1;
    // grid
    ctx.strokeStyle = token("--border");
    ctx.fillStyle = token("--text-muted");
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = (m * i) / 4, y = top + plotH - (v / m) * plotH;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
      ctx.fillText(yFormat(v), left - 6, y);
    }
    const n = series.length, gap = Math.min(18, plotW / n * 0.3), bw = plotW / n - gap;
    series.forEach((s, i) => {
      const x = left + i * (bw + gap) + gap / 2;
      const bh = (s.value / m) * plotH;
      ctx.fillStyle = s.colour;
      roundRect(ctx, x, top + plotH - bh, bw, bh, 5);
      ctx.fill();
      ctx.fillStyle = token("--text");
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(yFormat(s.value), x + bw / 2, top + plotH - bh - 3);
      ctx.fillStyle = token("--text-muted");
      ctx.textBaseline = "top";
      ctx.fillText(s.label, x + bw / 2, top + plotH + 6);
    });
  }

  /* Grouped bars: categories × [{name, colour, values}] */
  function grouped(canvas, categories, groups, { height, max = 1, yFormat = (v) => v.toFixed(2) } = {}) {
    const { ctx, width, height: h } = setup(canvas, height || 260);
    const left = 44, bottom = 56, top = 24, right = 10;
    const plotW = width - left - right, plotH = h - top - bottom;
    ctx.strokeStyle = token("--border");
    ctx.fillStyle = token("--text-muted");
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = (max * i) / 4, y = top + plotH - (v / max) * plotH;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
      ctx.fillText(yFormat(v), left - 6, y);
    }
    const n = categories.length, catW = plotW / n, inner = catW * 0.7, bw = inner / groups.length;
    categories.forEach((cat, i) => {
      const x0 = left + i * catW + (catW - inner) / 2;
      groups.forEach((g, j) => {
        const v = g.values[i], bh = (v / max) * plotH, x = x0 + j * bw;
        ctx.fillStyle = g.colour;
        roundRect(ctx, x + 1, top + plotH - bh, bw - 2, bh, 4);
        ctx.fill();
        ctx.fillStyle = token("--text");
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = "11px " + token("--sans");
        ctx.fillText(yFormat(v), x + bw / 2, top + plotH - bh - 2);
      });
      ctx.fillStyle = token("--text-muted");
      ctx.textBaseline = "top";
      ctx.font = "11px " + token("--sans");
      wrapText(ctx, cat, left + i * catW + catW / 2, top + plotH + 6, catW - 6, 13);
    });
    // legend
    let lx = left;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = "12px " + token("--sans");
    groups.forEach((g) => {
      ctx.fillStyle = g.colour;
      roundRect(ctx, lx, 4, 12, 12, 3); ctx.fill();
      ctx.fillStyle = token("--text-muted");
      ctx.fillText(g.name, lx + 16, 10);
      lx += 16 + ctx.measureText(g.name).width + 18;
    });
  }

  function roundRect(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function wrapText(ctx, text, x, y, maxW, lh) {
    const words = text.split(" ");
    let line = "", ly = y;
    for (const w of words) {
      const test = line ? line + " " + w : w;
      if (ctx.measureText(test).width > maxW && line) {
        ctx.fillText(line, x, ly); line = w; ly += lh;
      } else line = test;
    }
    ctx.fillText(line, x, ly);
  }

  return { gauge, hbar, vbar, grouped, token };
})();
