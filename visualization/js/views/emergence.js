// View A: Emergence overview.  Owner: Track 2.
// Heatmap: x = step (scales.stepScale, ordinal), y = layer, color = kurtosis
// (colors.magnitudeScale, log) for state.hook. Below it, sharing the x-axis, a separate
// small line chart of ppl_ratio (its own y-axis; never a dual axis on the heatmap).
// Interactions: click cell -> state.set({step, layer}); brushX -> state.set({stepRange}).
// Highlight rows listed in state.highlighted (from View E).
import { magnitudeScale } from "../colors.js";
import { stepScale, stepAxis, stepCenter, formatStep } from "../scales.js";
import { showTooltip, hideTooltip } from "../tooltip.js";

const MIN_W = 700;
const M = { top: 22, right: 190, bottom: 4, left: 72 };
const HEAT_H = 260;
const LINE_H = 100;
const LINE_GAP = 34; // room for the heatmap's x-axis labels
const AXIS_H = 52; // the line chart's x-axis plus the "Training step" title

export function createEmergenceView(el, { data, state }) {
  const W = Math.max(MIN_W, Math.floor(el.clientWidth));
  const innerW = W - M.left - M.right;
  const totalH = M.top + HEAT_H + LINE_GAP + LINE_H + AXIS_H + M.bottom;

  const svg = d3
    .select(el)
    .selectAll("svg")
    .data([0])
    .join("svg")
    .attr("viewBox", `0 0 ${W} ${totalH}`)
    .attr("width", W)
    .style("display", "block");
  svg.selectAll("*").remove();

  const x = stepScale(data.steps, [0, innerW]);
  const y = d3.scaleBand().domain(d3.range(data.nLayers)).range([0, HEAT_H]).paddingInner(0.06);

  const root = svg.append("g").attr("transform", `translate(${M.left},${M.top})`);
  const heat = root.append("g");
  const selection = root.append("rect").attr("class", "selection").attr("fill", "none")
    .attr("stroke", "var(--accent)").attr("stroke-width", 2).style("pointer-events", "none");

  // Highlight rows brushed in View E (layers of the current hook), drawn above the cells.
  const marks = root.append("g").style("pointer-events", "none");

  // Brush over the heatmap: drag = stepRange; click = select a cell; hover = tooltip.
  // The brush overlay is on top, so it dispatches cell hover/click itself.
  let cellData = new Map();
  const cellAt = (e) => {
    const [px, py] = d3.pointer(e, heat.node());
    if (px < 0 || px > innerW || py < 0 || py > HEAT_H) return null;
    const layer = Math.min(data.nLayers - 1, Math.floor(py / (HEAT_H / data.nLayers)));
    return cellData.get(`${stepAtX(px)}-${layer}`) ?? null;
  };
  const brush = d3.brushX().extent([[0, 0], [innerW, HEAT_H]])
    .on("end", (e) => {
      if (!e.sourceEvent) return; // programmatic move (state -> brush)
      if (!e.selection) {
        // a plain click (no drag): select the cell under the pointer and clear the range
        const c = cellAt(e.sourceEvent);
        state.set(c ? { step: c.step, layer: c.layer, stepRange: null } : { stepRange: null });
        return;
      }
      const inside = data.steps.filter((st) => {
        const cx = stepCenter(x, st);
        return cx >= e.selection[0] && cx <= e.selection[1];
      });
      state.set({ stepRange: inside.length ? [inside[0], inside[inside.length - 1]] : null });
    });
  const brushG = root.append("g").attr("class", "brush").call(brush);
  brushG.select(".overlay").style("cursor", "crosshair")
    .on("mousemove.tip", (e) => {
      const c = cellAt(e);
      if (!c) return hideTooltip();
      showTooltip(e, `<b>Step ${formatStep(c.step)} · Layer ${c.layer}</b>` +
        `<br>Kurtosis = ${c.k.toFixed(1)}`);
    })
    .on("mouseleave.tip", hideTooltip);
  brushG.select(".selection").attr("fill", "var(--accent)").attr("fill-opacity", 0.15)
    .attr("stroke", "var(--accent)");

  // y axis: layer index (every few layers so it stays legible)
  const everyN = Math.max(1, Math.ceil(data.nLayers / 8));
  root.append("g").attr("class", "axis")
    .call(d3.axisLeft(y).tickValues(d3.range(0, data.nLayers, everyN)).tickSizeOuter(0));
  root.append("text").attr("class", "axis-title").attr("transform", "rotate(-90)")
    .attr("x", -HEAT_H / 2).attr("y", -42).attr("text-anchor", "middle").text("Layer");

  // x axis under the heatmap
  root.append("g").attr("class", "axis").attr("transform", `translate(0,${HEAT_H})`).call(stepAxis(x));

  // --- ppl ratio line chart, sharing x
  const lineTop = HEAT_H + LINE_GAP;
  const line = root.append("g").attr("transform", `translate(0,${lineTop})`);
  const ratios = data.steps.map((s) => data.summaryAt(s).ppl_ratio);
  const defined = ratios.filter((r) => r != null);
  const yr = d3.scaleLinear()
    .domain([1, Math.max(1.05, d3.max(defined) ?? 1.05)]).nice().range([LINE_H, 0]);
  line.append("g").attr("class", "axis").call(d3.axisLeft(yr).ticks(3).tickSizeOuter(0));
  line.append("g").attr("class", "gridline")
    .call(d3.axisLeft(yr).ticks(3).tickSize(-innerW).tickFormat(""))
    .select(".domain").remove();
  line.append("path")
    .attr("fill", "none").attr("stroke", "var(--accent)").attr("stroke-width", 1.75)
    .attr("d", d3.line()
      .defined((_, i) => ratios[i] != null)
      .x((_, i) => stepCenter(x, data.steps[i]))
      .y((_, i) => yr(ratios[i]))(data.steps));
  line.append("text").attr("class", "axis-title").attr("x", innerW + 14).attr("y", LINE_H / 2 - 9)
    .text("Perplexity ratio");
  line.append("text").attr("class", "chart-note").attr("x", innerW + 14).attr("y", LINE_H / 2 + 11)
    .text("W8A8 / full precision");
  const marker = line.append("circle").attr("r", 4).attr("fill", "var(--accent)")
    .style("display", "none");
  line.append("g").attr("class", "axis").attr("transform", `translate(0,${LINE_H})`).call(stepAxis(x));
  line.append("text").attr("class", "axis-title").attr("x", innerW / 2).attr("y", LINE_H + 42)
    .attr("text-anchor", "middle").text("Training step");

  // Hover/click layer for the line chart: nearest step by band.
  line.append("rect").attr("width", innerW).attr("height", LINE_H).attr("fill", "transparent")
    .on("mousemove", (e) => {
      const step = stepAtX(d3.pointer(e)[0]);
      const r = data.summaryAt(step).ppl_ratio;
      showTooltip(e, `<b>Step ${formatStep(step)}</b>` +
        `<br>Perplexity ratio = ${r?.toFixed(3) ?? "n/a"}`);
    })
    .on("mouseleave", hideTooltip)
    .on("click", (e) => state.set({ step: stepAtX(d3.pointer(e)[0]) }));

  function stepAtX(px) {
    const i = Math.min(data.steps.length - 1, Math.max(0, Math.floor(px / (innerW / data.steps.length))));
    return data.steps[i];
  }

  // --- color legend (right of the heatmap), rebuilt when the hook (hence the domain) changes
  const legend = root.append("g").attr("transform", `translate(${innerW + 14},0)`);
  const defs = svg.append("defs");

  function drawHeatmap(hook) {
    const cells = [];
    for (const step of data.steps) {
      for (let layer = 0; layer < data.nLayers; layer++) {
        cells.push({ step, layer, k: data.summary(step, layer, hook).kurtosis });
      }
    }
    const vals = cells.map((c) => c.k).filter((v) => v > 0);
    const [lo, hi] = d3.extent(vals);
    const color = magnitudeScale([lo, hi > lo ? hi : lo * 10]);

    heat.selectAll("rect")
      .data(cells, (c) => `${c.step}-${c.layer}`)
      .join("rect")
      .attr("x", (c) => x(c.step))
      .attr("y", (c) => y(c.layer))
      .attr("width", x.bandwidth())
      .attr("height", y.bandwidth())
      .attr("fill", (c) => (c.k > 0 ? color(c.k) : "var(--neutral-mark)"))
      .style("pointer-events", "none");
    cellData = new Map(cells.map((c) => [`${c.step}-${c.layer}`, c]));

    drawLegend(color, lo, hi);
  }

  function drawLegend(color, lo, hi) {
    legend.selectAll("*").remove();
    defs.selectAll("*").remove();
    const gh = HEAT_H, gw = 12;
    const grad = defs.append("linearGradient").attr("id", "kurt-grad")
      .attr("x1", 0).attr("y1", 1).attr("x2", 0).attr("y2", 0);
    const stops = 16;
    for (let i = 0; i <= stops; i++) {
      const t = i / stops;
      grad.append("stop").attr("offset", t).attr("stop-color", color(lo * Math.pow(hi / lo, t)));
    }
    legend.append("rect").attr("width", gw).attr("height", gh).attr("fill", "url(#kurt-grad)");
    const ys = d3.scaleLog().domain([lo, hi]).range([gh, 0]);
    legend.append("g").attr("class", "axis").attr("transform", `translate(${gw},0)`)
      .call(d3.axisRight(ys).ticks(4, "~g").tickSizeOuter(0));
    legend.append("text").attr("class", "axis-title").attr("y", -8).text("Kurtosis");
  }

  function drawSelection(s) {
    if (s.layer == null || !data.steps.includes(s.step)) {
      selection.style("display", "none");
      return;
    }
    selection.style("display", null)
      .attr("x", x(s.step) - 1).attr("y", y(s.layer) - 1)
      .attr("width", x.bandwidth() + 2).attr("height", y.bandwidth() + 2);
    const r = data.summaryAt(s.step).ppl_ratio;
    if (r == null) marker.style("display", "none");
    else marker.style("display", null).attr("cx", stepCenter(x, s.step)).attr("cy", yr(r));
  }

  let lastHook = null;
  function render(s) {
    if (s.hook !== lastHook) {
      lastHook = s.hook;
      drawHeatmap(s.hook);
    }
    drawSelection(s);
    drawHighlights(s);
    syncBrush(s);
  }

  function drawHighlights(s) {
    const rows = [...new Set(s.highlighted.filter((h) => h.hook === s.hook).map((h) => h.layer))];
    marks.selectAll("rect").data(rows, (l) => l).join("rect")
      .attr("x", -2).attr("width", innerW + 4)
      .attr("y", (l) => y(l) - 1).attr("height", y.bandwidth() + 2)
      .attr("fill", "none").attr("stroke", "var(--text-primary)")
      .attr("stroke-width", 1.2).attr("stroke-dasharray", "4 2");
  }

  // Keep the brush rectangle in step with state.stepRange (e.g. set from the console or reset).
  function syncBrush(s) {
    const want = s.stepRange
      ? [x(s.stepRange[0]), x(s.stepRange[1]) + x.bandwidth()]
      : null;
    const cur = d3.brushSelection(brushG.node());
    const same = (!want && !cur) || (want && cur && Math.abs(want[0] - cur[0]) < 1 &&
      Math.abs(want[1] - cur[1]) < 1);
    if (!same) brushG.call(brush.move, want);
  }

  render(state.get());
  state.subscribe(render);
}
