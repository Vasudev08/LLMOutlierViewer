// View C: Channel trajectory.  Owner: Track 1.
// state.channel's magnitude over training (x = shared ordinal step axis from scales.js,
// y = log). One line per layer: selected layer in --accent, the rest in --neutral-mark
// (24 lines cannot each get a categorical color). A Max / RMS toggle: max |x| (or
// max_abs_nopos0 when state.hidePos0) shows the largest value, RMS shows whether the
// channel is large on every token or only on a few. Dashed reference line at 6 (Max
// only). The y domain is fixed per channel, so changing the layer never rescales.
// Marks state.step and shades state.stepRange. Only meaningful for residual hooks.
// Interactions: hover snaps to the nearest step and nearest line; click -> state.set({layer}).
import { stepScale, stepAxis, stepCenter, formatStep } from "../scales.js";
import { showTooltip, hideTooltip } from "../tooltip.js";

const MIN_W = 480;
const H = 520;
const M = { top: 14, right: 52, bottom: 52, left: 72 };
const OUTLIER_THRESHOLD = 6;
const MODES = [
  { key: "max", label: "Max" },
  { key: "rms", label: "RMS" },
];

// Kept outside the view so it survives the re-mount on window resize.
let mode = "max";

export function createTrajectoryView(el, { data, state }) {
  const W = Math.max(MIN_W, Math.floor(el.clientWidth));
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;
  const root = d3.select(el);
  root.selectAll("*").remove();

  // --- header: channel title and Max / RMS toggle
  const header = root.append("div").attr("class", "view-header");
  const title = header.append("span").attr("class", "view-title");
  const toggle = header.append("div").attr("class", "toggle").attr("role", "group")
    .attr("aria-label", "Statistic");
  toggle.selectAll("button").data(MODES).join("button").attr("type", "button")
    .text((m) => m.label)
    .on("click", (_, m) => {
      mode = m.key;
      render(state.get());
    });
  const note = root.append("p").attr("class", "view-note");

  const svg = root.append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", W)
    .style("display", "block");
  const g = svg.append("g").attr("transform", `translate(${M.left},${M.top})`);

  const x = stepScale(data.steps, [0, innerW]);
  const y = d3.scaleLog().range([innerH, 0]);

  const rangeBand = g.append("rect").attr("y", 0).attr("height", innerH)
    .attr("fill", "var(--accent)").attr("fill-opacity", 0.1);
  const grid = g.append("g").attr("class", "gridline");
  const yAxis = g.append("g").attr("class", "axis");
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${innerH})`)
    .call(stepAxis(x));
  g.append("text").attr("class", "axis-title").attr("x", innerW / 2).attr("y", innerH + 44)
    .attr("text-anchor", "middle").text("Training step");
  const yTitle = g.append("text").attr("class", "axis-title").attr("transform", "rotate(-90)")
    .attr("x", -innerH / 2).attr("y", -52).attr("text-anchor", "middle");

  const refLine = g.append("g");
  refLine.append("line").attr("x1", 0).attr("x2", innerW)
    .attr("stroke", "var(--text-muted)").attr("stroke-dasharray", "4 3");
  refLine.append("text").attr("class", "chart-note").attr("x", 4).attr("dy", "-0.4em")
    .text(`Outlier threshold (${OUTLIER_THRESHOLD})`);

  const stepMark = g.append("line").attr("y1", 0).attr("y2", innerH)
    .attr("stroke", "var(--text-secondary)").attr("stroke-width", 1);
  const lines = g.append("g").attr("fill", "none").style("pointer-events", "none");
  const endLabel = g.append("text").attr("class", "chart-note").attr("dx", 6).attr("dy", "0.35em")
    .style("fill", "var(--accent)").style("font-weight", 600);
  const crosshair = g.append("line").attr("y1", 0).attr("y2", innerH)
    .attr("stroke", "var(--text-muted)").attr("stroke-dasharray", "2 2")
    .style("pointer-events", "none").style("display", "none");
  const dot = g.append("circle").attr("r", 3.5).attr("fill", "var(--text-primary)")
    .style("pointer-events", "none").style("display", "none");
  const overlay = g.append("rect").attr("width", innerW).attr("height", innerH)
    .attr("fill", "transparent").style("cursor", "pointer");

  const line = d3.line().x((_, i) => stepCenter(x, data.steps[i])).y((v) => y(v));

  let current = null; // {series: Float32Array[] per layer, stat}
  let hovered = null; // layer under the pointer
  let renderId = 0;

  const statFor = (s) => (mode === "rms" ? "rms" : s.hidePos0 ? "max_abs_nopos0" : "max_abs");
  const statLabel = (stat) =>
    ({ max_abs: "Max Abs", max_abs_nopos0: "Max Abs (pos ≥ 1)", rms: "RMS" })[stat];

  function showMessage(text) {
    current = null;
    note.style("display", null).text(text);
    svg.style("display", "none");
  }

  async function render(s) {
    const id = ++renderId;
    toggle.selectAll("button").attr("aria-pressed", (m) => String(m.key === mode));
    const hook = data.hook(s.hook);
    title.text(s.channel == null ? "No channel selected"
      : `Channel ${s.channel}` + (s.layer == null ? "" : ` · Layer ${s.layer} highlighted`) +
        (data.tokenViewHooks.includes(s.hook) && data.isTracked(s.channel) ? " · Tracked" : ""));
    if (s.channel == null) return showMessage("Select a channel in View B.");
    if (!hook.residual) {
      return showMessage("Not a residual-stream hook: channel c in one layer is unrelated to " +
        "channel c in another, so a channel's trajectory across layers is not meaningful. " +
        "Switch to qkv_in or mlp_up_in.");
    }
    if (s.channel >= hook.channels) return showMessage(`${s.hook} has no channel ${s.channel}.`);

    const stats = await data.channelStats(s.hook);
    if (id !== renderId) return; // a newer render started while loading
    note.style("display", "none");
    svg.style("display", null);

    const stat = statFor(s);
    const series = d3.range(data.nLayers)
      .map((layer) => data.channelSeries(stats, s.hook, layer, stat, s.channel));
    current = { series, stat };

    // Fixed per (channel, stat): every layer and step, plus the threshold in Max mode.
    const showRef = mode === "max";
    const all = series.flatMap((a) => Array.from(a)).filter((v) => v > 0);
    const lo = d3.min(all) ?? 0.1;
    const hi = Math.max(d3.max(all) ?? 1, showRef ? OUTLIER_THRESHOLD : 0);
    y.domain([lo / 1.15, hi * 1.15]);

    yAxis.call(d3.axisLeft(y).ticks(5, "~g").tickSizeOuter(0));
    // Gridlines only at labelled ticks (a log scale's ticks() also returns the minor ones).
    const fmt = y.tickFormat(5, "~g");
    grid.call(d3.axisLeft(y).tickValues(y.ticks(5).filter((v) => fmt(v) !== ""))
      .tickSize(-innerW).tickFormat("")).select(".domain").remove();
    yTitle.text(statLabel(stat));
    refLine.style("display", showRef ? null : "none")
      .attr("transform", `translate(0,${y(OUTLIER_THRESHOLD)})`);

    drawLines(s);
    drawMarks(s);
  }

  function drawLines(s) {
    if (!current) return;
    // Selected layer last (on top), hovered layer just below it.
    const order = d3.sort(d3.range(data.nLayers),
      (l) => (l === s.layer ? 2 : l === hovered ? 1 : 0));
    const safe = (a) => Array.from(a, (v) => Math.max(v, y.domain()[0]));
    lines.selectAll("path").data(order, (l) => l).join("path")
      .attr("d", (l) => line(safe(current.series[l])))
      .attr("stroke", (l) => (l === s.layer ? "var(--accent)"
        : l === hovered ? "var(--text-secondary)" : "var(--neutral-mark)"))
      .attr("stroke-width", (l) => (l === s.layer ? 2.25 : l === hovered ? 1.5 : 1))
      .attr("stroke-opacity", (l) => (l === s.layer || l === hovered ? 1 : 0.7))
      .order();

    const last = data.steps.length - 1;
    if (s.layer == null) endLabel.text("");
    else endLabel.text(`L${s.layer}`).attr("x", stepCenter(x, data.steps[last]))
      .attr("y", y(Math.max(current.series[s.layer][last], y.domain()[0])));
  }

  function drawMarks(s) {
    if (data.steps.includes(s.step)) {
      stepMark.style("display", null).attr("x1", stepCenter(x, s.step))
        .attr("x2", stepCenter(x, s.step));
    } else stepMark.style("display", "none");
    if (s.stepRange) {
      const [a, b] = s.stepRange;
      rangeBand.style("display", null).attr("x", x(a)).attr("width", x(b) + x.bandwidth() - x(a));
    } else rangeBand.style("display", "none");
  }

  // --- hover: nearest step (band) and nearest line in log space at that step
  function pointAt(e) {
    if (!current) return null;
    const [px, py] = d3.pointer(e, g.node());
    const i = Math.min(data.steps.length - 1,
      Math.max(0, Math.floor(px / (innerW / data.steps.length))));
    const target = Math.log(y.invert(py));
    const layer = d3.minIndex(current.series,
      (a) => Math.abs(Math.log(Math.max(a[i], y.domain()[0])) - target));
    return { i, step: data.steps[i], layer, value: current.series[layer][i] };
  }
  overlay
    .on("mousemove", (e) => {
      const p = pointAt(e);
      if (!p) return;
      const cx = stepCenter(x, p.step);
      crosshair.style("display", null).attr("x1", cx).attr("x2", cx);
      dot.style("display", null).attr("cx", cx).attr("cy", y(Math.max(p.value, y.domain()[0])));
      if (p.layer !== hovered) {
        hovered = p.layer;
        drawLines(state.get());
      }
      const s = state.get();
      const sel = s.layer != null && s.layer !== p.layer
        ? `<br>Layer ${s.layer} (selected) = ${current.series[s.layer][p.i].toFixed(2)}` : "";
      showTooltip(e, `<b>Step ${formatStep(p.step)} · Layer ${p.layer}</b>` +
        `<br>${statLabel(current.stat)} = ${p.value.toFixed(2)}${sel}`);
    })
    .on("mouseleave", () => {
      hideTooltip();
      crosshair.style("display", "none");
      dot.style("display", "none");
      hovered = null;
      drawLines(state.get());
    })
    .on("click", (e) => {
      const p = pointAt(e);
      if (p) state.set({ layer: p.layer });
    });

  render(state.get());
  state.subscribe((s, changed) => {
    // The layer is in the title too, so a layer change re-renders (the stats are cached).
    if (["channel", "hook", "hidePos0", "layer"].some((k) => changed.has(k))) return render(s);
    if (changed.has("step") || changed.has("stepRange")) drawMarks(s);
  });
}
