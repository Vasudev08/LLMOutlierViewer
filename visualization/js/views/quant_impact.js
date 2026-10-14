// View E: Quantization impact at state.step.  Owner: Track 2.
// Scatter, one point per (layer, hook): x = max_over_median (log), y = rel_err_w8a8.
// Hooks are identity -> categorical slots 1-4 in HOOKS order (legend + shape as a
// secondary encoding, since 4 hues on a scatter exceed the all-pairs-safe 3).
// Points animate (d3.transition) when the step changes. d3.brush ->
// state.set({highlighted: [{layer, hook}, ...]}). Tooltip shows a8 vs w8 errors.
import { categorical } from "../colors.js";
import { formatStep } from "../scales.js";
import { showTooltip, hideTooltip } from "../tooltip.js";

const W = 520;
const H = 340;
const M = { top: 10, right: 120, bottom: 44, left: 54 };
const SYMBOLS = [d3.symbolCircle, d3.symbolSquare, d3.symbolTriangle, d3.symbolDiamond];
const TRANSITION_MS = 450;

export function createQuantImpactView(el, { data, state }) {
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;
  const hooks = data.hooks.map((h) => h.name);

  // All points for one step; entries with missing fields (partial datasets) are skipped.
  function pointsAt(step) {
    const pts = [];
    for (let layer = 0; layer < data.nLayers; layer++) {
      for (const hook of hooks) {
        const s = data.summary(step, layer, hook);
        if (s.max_over_median > 0 && s.rel_err_w8a8 != null) {
          pts.push({ key: `${layer}-${hook}`, layer, hook, s });
        }
      }
    }
    return pts;
  }

  // Fixed axes over every step, so points move between steps instead of the frame rescaling.
  const all = data.steps.flatMap(pointsAt);
  const svg = d3.select(el).selectAll("svg").data([0]).join("svg")
    .attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%")
    .style("max-width", `${W}px`).style("display", "block");
  svg.selectAll("*").remove();

  if (all.length === 0) {
    svg.append("text").attr("x", W / 2).attr("y", H / 2).attr("text-anchor", "middle")
      .style("fill", "var(--text-muted)").style("font-size", "12px")
      .text("No quantization data in this dataset (run `oee run --only quant`).");
    return;
  }

  const xExtent = d3.extent(all, (p) => p.s.max_over_median);
  const x = d3.scaleLog().domain([Math.min(xExtent[0], 1) * 0.9, xExtent[1] * 1.15])
    .range([0, innerW]);
  const y = d3.scaleLinear().domain([0, d3.max(all, (p) => p.s.rel_err_w8a8) * 1.08])
    .nice().range([innerH, 0]);

  const root = svg.append("g").attr("transform", `translate(${M.left},${M.top})`);
  root.append("g").attr("class", "gridline")
    .call(d3.axisLeft(y).ticks(5).tickSize(-innerW).tickFormat("")).select(".domain").remove();
  root.append("g").attr("class", "axis").attr("transform", `translate(0,${innerH})`)
    .call(d3.axisBottom(x).ticks(5, "~g").tickSizeOuter(0));
  root.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5, "~g").tickSizeOuter(0));
  const label = (txt, attrs) => root.append("text").attr("class", "axis-label")
    .style("fill", "var(--text-secondary)").style("font-size", "11px")
    .attr("text-anchor", "middle").attr("x", attrs.x).attr("y", attrs.y)
    .attr("transform", attrs.rotate ? "rotate(-90)" : null).text(txt);
  label("outlier severity: max |x| / median channel max (log)", { x: innerW / 2, y: innerH + 36 });
  label("relative output error (W8A8)", { x: -innerH / 2, y: -40, rotate: true });
  const title = root.append("text").attr("x", innerW).attr("y", 12).attr("text-anchor", "end")
    .style("fill", "var(--text-muted)").style("font-size", "11px");

  // Legend: hook = colour + shape.
  const legend = root.append("g").attr("transform", `translate(${innerW + 16},4)`);
  hooks.forEach((hook, i) => {
    const row = legend.append("g").attr("transform", `translate(0,${i * 18})`);
    row.append("path").attr("transform", "translate(6,6)").attr("fill", categorical(i))
      .attr("d", d3.symbol(SYMBOLS[i], 60)());
    row.append("text").attr("x", 18).attr("y", 10).style("fill", "var(--text-secondary)")
      .style("font-size", "11px").text(hook);
  });

  const dots = root.append("g");
  const brushG = root.append("g").attr("class", "brush");
  const brush = d3.brush().extent([[0, 0], [innerW, innerH]])
    .on("end", (e) => {
      if (!e.sourceEvent) return; // ignore programmatic moves
      if (!e.selection) return state.set({ highlighted: [] });
      const [[x0, y0], [x1, y1]] = e.selection;
      const inside = currentPoints.filter((p) => {
        const px = x(p.s.max_over_median), py = y(p.s.rel_err_w8a8);
        return px >= x0 && px <= x1 && py >= y0 && py <= y1;
      });
      state.set({ highlighted: inside.map((p) => ({ layer: p.layer, hook: p.hook })) });
    });
  brushG.call(brush);

  let currentPoints = [];
  let firstDraw = true;

  function render(s, changed) {
    if (changed?.has("step") || firstDraw) {
      currentPoints = pointsAt(s.step);
      title.text(`step ${formatStep(s.step)}`);
      const t = firstDraw ? null : d3.transition().duration(TRANSITION_MS);
      dots.selectAll("path.pt").data(currentPoints, (p) => p.key).join(
        (enter) => enter.append("path").attr("class", "pt")
          .attr("transform", (p) => pos(p)).style("cursor", "pointer"),
        (update) => update,
        (exit) => exit.remove(),
      )
        .attr("d", (p) => d3.symbol(SYMBOLS[hooks.indexOf(p.hook)], 46)())
        .attr("fill", (p) => categorical(hooks.indexOf(p.hook)))
        .on("mousemove", (e, p) => showTooltip(e, tip(p)))
        .on("mouseleave", hideTooltip)
        .on("click", (_, p) => state.set({ layer: p.layer, hook: p.hook }))
        .call((sel) => (t ? sel.transition(t) : sel).attr("transform", pos));
      firstDraw = false;
    }
    styleSelection(s);
  }

  const pos = (p) => `translate(${x(p.s.max_over_median)},${y(p.s.rel_err_w8a8)})`;

  function tip(p) {
    const f = (v) => (v == null ? "n/a" : v.toFixed(4));
    return `layer ${p.layer} · ${p.hook}<br>max/median ${p.s.max_over_median.toFixed(1)}` +
      `<br>W8A8 error ${f(p.s.rel_err_w8a8)}` +
      `<br>activations only (a8) ${f(p.s.rel_err_a8)}` +
      `<br>weights only (w8) ${f(p.s.rel_err_w8)}`;
  }

  // Selected (layer, hook) gets an outline; brushed points stay opaque, others fade.
  function styleSelection(s) {
    const marked = new Set(s.highlighted.map((h) => `${h.layer}-${h.hook}`));
    dots.selectAll("path.pt")
      .attr("opacity", (p) => (marked.size === 0 || marked.has(p.key) ? 0.95 : 0.2))
      .attr("stroke", (p) => (p.layer === s.layer && p.hook === s.hook ? "var(--text-primary)" : "none"))
      .attr("stroke-width", 1.8);
  }

  render(state.get(), null);
  state.subscribe(render);
}
