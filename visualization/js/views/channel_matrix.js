// View B: Channel × layer matrix at state.step.  Owner: Track 1.
// Rows = channels whose max over layers passes the threshold slider at this step (top
// MAX_ROWS by that value), columns = layers, color = max_abs (max_abs_nopos0 when
// state.hidePos0). Rows are ordered by each channel's peak over *all* steps, so playing
// through training adds and removes rows without reshuffling them. The color domain is
// fixed per hook across steps, so growth shows as darkening. The selected channel is
// always shown; small dots mark its cells above the threshold, and the threshold is marked
// on the color bar. Cells are drawn on a <canvas>; axes, labels and highlights are SVG.
// For non-residual hooks a note says rows are not the same coordinate across layers.
// Layers brushed in View E (state.highlighted, current hook) get a dashed column outline,
// as in View A.
// Interactions: click row label -> state.set({channel}); click cell -> also set layer.
import { magnitudeScale } from "../colors.js";
import { formatStep } from "../scales.js";
import { showTooltip, hideTooltip } from "../tooltip.js";

const MIN_W = 480;
const M = { top: 22, right: 96, bottom: 44, left: 76 };
const PLOT_H = 520;
const H = M.top + PLOT_H + M.bottom;
const MAX_ROWS = 64;
const MAX_ROW_H = 16;
const MIN_LABEL_H = 11; // label every row only when rows are at least this tall
const CANVAS_SCALE = 2; // canvas pixels per chart pixel
const THRESHOLD = { min: 2, max: 100, initial: 6 };

// Kept outside the view so it survives the re-mount on window resize.
let threshold = THRESHOLD.initial;

export function createChannelMatrixView(el, { data, state }) {
  const W = Math.max(MIN_W, Math.floor(el.clientWidth));
  const innerW = W - M.left - M.right;
  const root = d3.select(el);
  root.selectAll("*").remove();

  // --- header: threshold slider, row count, non-residual note
  const header = root.append("div").attr("class", "view-header");
  const sliderLabel = header.append("label");
  sliderLabel.append("span").text("Outlier threshold: Max Abs >");
  const toSlider = d3.scaleLog().domain([THRESHOLD.min, THRESHOLD.max]).range([0, 100]);
  const slider = sliderLabel.append("input").attr("type", "range")
    .attr("min", 0).attr("max", 100).attr("step", 1)
    .property("value", toSlider(threshold));
  const thresholdText = sliderLabel.append("span").attr("class", "matrix-threshold");
  const countText = header.append("span").attr("class", "matrix-count");
  const note = root.append("p").attr("class", "view-note")
    .text("Not a residual-stream hook: channel c in one layer is unrelated to channel c in " +
      "another, so horizontal stripes here mean nothing.");

  slider.on("input", (e) => {
    const v = toSlider.invert(+e.target.value);
    threshold = v < 10 ? Math.round(v * 2) / 2 : Math.round(v);
    render(state.get());
  });

  // --- canvas (cells) under an SVG (axes, labels, highlights), both scaled with the panel
  const wrap = root.append("div").attr("class", "matrix-wrap").style("position", "relative");
  const canvas = wrap.append("canvas")
    .attr("width", innerW * CANVAS_SCALE).attr("height", PLOT_H * CANVAS_SCALE)
    .style("position", "absolute")
    .style("left", `${(M.left / W) * 100}%`).style("top", `${(M.top / H) * 100}%`)
    .style("width", `${(innerW / W) * 100}%`).style("height", `${(PLOT_H / H) * 100}%`);
  const ctx = canvas.node().getContext("2d");
  ctx.scale(CANVAS_SCALE, CANVAS_SCALE);

  const svg = wrap.append("svg").attr("viewBox", `0 0 ${W} ${H}`)
    .attr("width", "100%").style("display", "block").style("position", "relative");
  const g = svg.append("g").attr("transform", `translate(${M.left},${M.top})`);

  const x = d3.scaleBand().domain(d3.range(data.nLayers)).range([0, innerW]).paddingInner(0.08);
  const everyN = Math.max(1, Math.ceil(data.nLayers / 12));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${PLOT_H})`)
    .call(d3.axisBottom(x).tickValues(d3.range(0, data.nLayers, everyN)).tickSizeOuter(0));
  g.append("text").attr("class", "axis-title").attr("x", innerW / 2).attr("y", PLOT_H + 38)
    .attr("text-anchor", "middle").text("Layer");
  g.append("text").attr("class", "axis-title").attr("transform", "rotate(-90)")
    .attr("x", -PLOT_H / 2).attr("y", -60).attr("text-anchor", "middle").text("Channel");

  const labels = g.append("g").attr("class", "matrix-labels");
  const empty = g.append("text").attr("class", "chart-empty").attr("x", innerW / 2)
    .attr("y", PLOT_H / 2).attr("text-anchor", "middle");
  const layerMarks = g.append("g").style("pointer-events", "none");
  const rowMark = g.append("rect").attr("fill", "none").attr("stroke", "var(--accent)")
    .attr("stroke-width", 1.5).style("pointer-events", "none");
  const cellMark = g.append("rect").attr("fill", "none").attr("stroke", "var(--text-primary)")
    .attr("stroke-width", 1.5).style("pointer-events", "none");
  const aboveDots = g.append("g").style("pointer-events", "none");
  const overlay = g.append("rect").attr("width", innerW).attr("height", PLOT_H)
    .attr("fill", "transparent").style("cursor", "pointer");

  const legend = g.append("g").attr("transform", `translate(${innerW + 14},0)`);
  const defs = svg.append("defs");

  // --- per (hook, stat): peak over all steps and layers, and the fixed color scale
  const prepared = new Map();
  function prepare(hook, stat, stats) {
    const key = `${hook}/${stat}`;
    if (prepared.has(key)) return prepared.get(key);
    const C = data.hook(hook).channels;
    const peak = new Float32Array(C);
    const sample = [];
    for (const step of data.steps) {
      for (let layer = 0; layer < data.nLayers; layer++) {
        const v = data.channelVector(stats, hook, step, layer, stat);
        for (let c = 0; c < C; c++) {
          if (v[c] > peak[c]) peak[c] = v[c];
          if (c % 7 === 0) sample.push(v[c]);
        }
      }
    }
    // Start the ramp at the typical cell, so the color range is spent on the large ones.
    const hi = d3.max(peak);
    const lo = Math.min(d3.median(sample.filter((v) => v > 0)) ?? 1, hi / 10);
    const p = { peak, color: magnitudeScale([lo, hi]), lo, hi };
    prepared.set(key, p);
    return p;
  }

  let current = null; // what is drawn: {rows, rowH, values(row, layer), hook}
  let renderId = 0;

  async function render(s) {
    const id = ++renderId;
    const stats = await data.channelStats(s.hook);
    if (id !== renderId) return; // a newer render started while loading
    const stat = s.hidePos0 ? "max_abs_nopos0" : "max_abs";
    const { peak, color, lo, hi } = prepare(s.hook, stat, stats);
    const C = data.hook(s.hook).channels;
    const residual = data.hook(s.hook).residual;
    note.style("display", residual ? "none" : null);

    // Max over layers at this step decides which channels pass.
    const layerVecs = d3.range(data.nLayers)
      .map((layer) => data.channelVector(stats, s.hook, s.step, layer, stat));
    const stepPeak = new Float32Array(C);
    for (const v of layerVecs) for (let c = 0; c < C; c++) if (v[c] > stepPeak[c]) stepPeak[c] = v[c];

    const passing = d3.range(C).filter((c) => stepPeak[c] > threshold);
    const shown = d3.sort(passing, (c) => -stepPeak[c]).slice(0, MAX_ROWS);
    const sel = s.channel != null && s.channel < C ? s.channel : null;
    if (sel != null && !shown.includes(sel)) shown.push(sel);
    const rows = d3.sort(shown, (c) => -peak[c], (c) => c);

    const stepLabel = `Step ${formatStep(s.step)}`;
    thresholdText.text(d3.format("~g")(threshold));
    countText.text(passing.length > MAX_ROWS
      ? `Top ${MAX_ROWS} of ${passing.length} channels · ${stepLabel}`
      : `${passing.length} channel${passing.length === 1 ? "" : "s"} · ${stepLabel}`);
    empty.text(passing.length === 0
      ? `No channel exceeds ${d3.format("~g")(threshold)} at step ${formatStep(s.step)}` : "");
    if (passing.length === 0) empty.attr("y", rows.length ? PLOT_H / 2 + 20 : PLOT_H / 2);

    const rowH = rows.length ? Math.min(MAX_ROW_H, PLOT_H / rows.length) : MAX_ROW_H;
    current = { rows, rowH, layerVecs, hook: s.hook, stat };

    // cells
    ctx.clearRect(0, 0, innerW, PLOT_H);
    const gap = rowH >= MIN_LABEL_H ? 0.5 : 0;
    rows.forEach((c, r) => {
      for (let layer = 0; layer < data.nLayers; layer++) {
        ctx.fillStyle = color(Math.max(layerVecs[layer][c], lo));
        ctx.fillRect(x(layer), r * rowH, x.bandwidth(), rowH - gap);
      }
    });

    drawLabels(rows, rowH, sel);
    drawSelection(s, rows, rowH, sel, layerVecs);
    drawLegend(color, lo, hi, stat);
  }

  function drawLabels(rows, rowH, sel) {
    const every = rowH >= MIN_LABEL_H ? 1 : Math.ceil(MIN_LABEL_H / rowH);
    const fs = Math.min(13, Math.max(rowH - 2, MIN_LABEL_H));
    const items = labels.selectAll("g.row").data(rows, (c) => c).join((enter) => {
      const gr = enter.append("g").attr("class", "row").style("cursor", "pointer")
        .on("click", (_, c) => state.set({ channel: c }));
      gr.append("rect").attr("x", -M.left).attr("width", M.left - 2).attr("fill", "transparent");
      gr.append("text").attr("x", -12).attr("text-anchor", "end").attr("dy", "0.35em")
        .style("font-family", "var(--mono)");
      gr.append("circle").attr("cx", -6).attr("r", 2.5).attr("fill", "var(--text-secondary)");
      return gr;
    });
    items.attr("transform", (_, r) => `translate(0,${r * rowH})`);
    items.select("rect").attr("height", rowH);
    items.select("text").attr("y", rowH / 2).style("font-size", `${fs}px`)
      .style("fill", (c) => (c === sel ? "var(--accent)" : "var(--text-secondary)"))
      .style("font-weight", (c) => (c === sel ? 600 : null))
      .text((c, r) => (r % every === 0 || c === sel ? c : ""));
    items.select("circle").attr("cy", rowH / 2)
      .style("display", (c) => (isTokenHook() && data.isTracked(c) ? null : "none"));
  }

  const isTokenHook = () => data.tokenViewHooks.includes(current.hook);

  function drawSelection(s, rows, rowH, sel, layerVecs) {
    const r = sel == null ? -1 : rows.indexOf(sel);
    // Selected row only: a small dot in each cell above the threshold.
    const above = r < 0 ? [] : d3.range(data.nLayers).filter((l) => layerVecs[l][sel] > threshold);
    aboveDots.selectAll("circle").data(above).join("circle")
      .attr("cx", (l) => x(l) + x.bandwidth() / 2).attr("cy", r * rowH + rowH / 2)
      .attr("r", Math.min(3, rowH / 3)).attr("fill", "#fff")
      .attr("stroke", "var(--text-primary)").attr("stroke-width", 0.75);
    if (r < 0) {
      rowMark.style("display", "none");
      cellMark.style("display", "none");
      return;
    }
    rowMark.style("display", null).attr("x", -1).attr("y", r * rowH - 0.75)
      .attr("width", innerW + 2).attr("height", rowH + 1.5);
    if (s.layer == null) cellMark.style("display", "none");
    else cellMark.style("display", null).attr("x", x(s.layer) - 1).attr("y", r * rowH - 1)
      .attr("width", x.bandwidth() + 2).attr("height", rowH + 2);
  }

  // Layers brushed in View E, for the current hook: dashed column outlines (as in View A).
  function drawHighlights(s) {
    const cols = [...new Set(s.highlighted.filter((h) => h.hook === s.hook).map((h) => h.layer))];
    layerMarks.selectAll("rect").data(cols, (l) => l).join("rect")
      .attr("x", (l) => x(l) - 2).attr("width", x.bandwidth() + 4)
      .attr("y", -2).attr("height", PLOT_H + 4)
      .attr("fill", "none").attr("stroke", "var(--text-primary)")
      .attr("stroke-width", 1.2).attr("stroke-dasharray", "4 2");
  }

  function drawLegend(color, lo, hi, stat) {
    legend.selectAll("*").remove();
    defs.selectAll("*").remove();
    const gh = PLOT_H, gw = 14;
    const grad = defs.append("linearGradient").attr("id", "matrix-grad")
      .attr("x1", 0).attr("y1", 1).attr("x2", 0).attr("y2", 0);
    for (let i = 0; i <= 16; i++) {
      const t = i / 16;
      grad.append("stop").attr("offset", t).attr("stop-color", color(lo * Math.pow(hi / lo, t)));
    }
    legend.append("rect").attr("width", gw).attr("height", gh).attr("fill", "url(#matrix-grad)");
    const ys = d3.scaleLog().domain([lo, hi]).range([gh, 0]);
    legend.append("g").attr("class", "axis").attr("transform", `translate(${gw},0)`)
      .call(d3.axisRight(ys).ticks(4, "~g").tickSizeOuter(0));
    legend.append("text").attr("class", "axis-title").attr("y", -8).text("Max Abs");
    if (stat === "max_abs_nopos0") {
      legend.append("text").attr("class", "chart-note").attr("y", gh + 20).text("pos ≥ 1");
    }
    // Threshold mark on the color bar: shades above the line pass the threshold.
    if (threshold > lo && threshold < hi) {
      legend.append("line").attr("x1", -4).attr("x2", gw + 4)
        .attr("y1", ys(threshold)).attr("y2", ys(threshold))
        .attr("stroke", "var(--text-primary)").attr("stroke-width", 2);
      legend.append("text").attr("class", "chart-note").attr("x", gw + 9).attr("y", ys(threshold))
        .attr("dy", "0.35em").style("fill", "var(--text-primary)").style("font-weight", 600)
        .text(d3.format("~g")(threshold));
    }
  }

  // --- hover / click on cells
  function cellAt(e) {
    if (!current || current.rows.length === 0) return null;
    const [px, py] = d3.pointer(e, g.node());
    const r = Math.floor(py / current.rowH);
    if (r < 0 || r >= current.rows.length) return null;
    const layer = Math.floor(px / (innerW / data.nLayers));
    if (layer < 0 || layer >= data.nLayers) return null;
    const channel = current.rows[r];
    return { channel, layer, value: current.layerVecs[layer][channel] };
  }
  overlay
    .on("mousemove", (e) => {
      const c = cellAt(e);
      if (!c) return hideTooltip();
      const label = current.stat === "max_abs" ? "Max Abs" : "Max Abs (pos ≥ 1)";
      const tracked = isTokenHook() && data.isTracked(c.channel) ? "<br>Tracked: token data in View D" : "";
      showTooltip(e, `<b>Channel ${c.channel} · Layer ${c.layer}</b>` +
        `<br>${label} = ${c.value.toFixed(2)}${tracked}`);
    })
    .on("mouseleave", hideTooltip)
    .on("click", (e) => {
      const c = cellAt(e);
      if (c) state.set({ channel: c.channel, layer: c.layer });
    });

  render(state.get());
  drawHighlights(state.get());
  state.subscribe((s, changed) => {
    if (["step", "hook", "hidePos0", "channel", "layer"].some((k) => changed.has(k))) render(s);
    if (changed.has("highlighted") || changed.has("hook")) drawHighlights(s);
  });
}
