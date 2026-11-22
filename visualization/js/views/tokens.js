// View D: Token view.  Owner: Track 1.
// The display text (first DISPLAY_LEN tokens of N_DISPLAY eval sequences) as <span>s,
// background = colors.divergingScale of state.channel's signed activation at
// (state.step, state.layer, state.hook). "Deviation" mode shades value minus the mean over
// the shown tokens instead, since many outlier channels are a same-sign offset on every
// token. The color scale is fixed across training by default (the channel's largest
// |x| over all steps at this layer, from the channel stats) so scrubbing shows emergence;
// "This step" rescales to the current step. Below: mean |x| per token category (bars on
// the same scale) and the top triggering tokens over the whole eval split.
// Only tracked channels and residual hooks have token data; say so otherwise.
// state.hidePos0 masks position 0 in the text, bars, trigger list and scale.
import { divergingScale, categoryColor } from "../colors.js";
import { formatStep } from "../scales.js";
import { showTooltip, hideTooltip } from "../tooltip.js";

const MODES = [
  { key: "value", label: "Value" },
  { key: "deviation", label: "Deviation" },
];
const SCALES = [
  { key: "training", label: "Training" },
  { key: "step", label: "This step" },
];
const CATEGORY_LABELS = {
  pos0: "position 0", newline: "newline", punct: "punctuation", frequent: "frequent", other: "other",
};
const BAR = { W: 380, rowH: 28, left: 104, right: 56 };
const LEGEND_W = 200;

// Kept outside the view so they survive the re-mount on window resize.
let mode = "value";
let scaleMode = "training";

// Visible form of a token: newlines become ↵ (plus the real break), so newline tokens show.
const showToken = (text) => text.replace(/\n/g, "↵\n");
// For the trigger list: escapes shown, newlines as ↵, and whitespace-only tokens as · per space.
const quoteToken = (text) => {
  const t = JSON.stringify(text).slice(1, -1).replace(/\\n/g, "↵");
  return text.trim() === "" ? t.replace(/ /g, "·") : t;
};
const escapeHtml = (s) =>
  s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);

export function createTokenView(el, { data, state }) {
  const root = d3.select(el);
  root.selectAll("*").remove();

  // --- header: title, mode toggles, color legend
  const header = root.append("div").attr("class", "view-header");
  const title = header.append("span").attr("class", "view-title");
  const toggle = (label, options, get, set) => {
    const wrap = header.append("label").attr("class", "needs-data").text(label);
    const grp = wrap.append("div").attr("class", "toggle").attr("role", "group")
      .attr("aria-label", label);
    grp.selectAll("button").data(options).join("button").attr("type", "button")
      .text((o) => o.label)
      .on("click", (_, o) => {
        set(o.key);
        render(state.get());
      });
    return () => grp.selectAll("button").attr("aria-pressed", (o) => String(o.key === get()));
  };
  const syncMode = toggle("Shade", MODES, () => mode, (k) => (mode = k));
  const syncScale = toggle("Scale", SCALES, () => scaleMode, (k) => (scaleMode = k));

  const legendBox = header.append("span").attr("class", "token-legend-box needs-data");
  const legendLabel = legendBox.append("span");
  const legendSvg = legendBox.append("svg").attr("width", LEGEND_W).attr("height", 34)
    .attr("class", "token-legend");
  const legendGrad = legendSvg.append("defs").append("linearGradient").attr("id", "token-grad");
  legendSvg.append("rect").attr("x", 14).attr("y", 2).attr("width", LEGEND_W - 28).attr("height", 10)
    .attr("fill", "url(#token-grad)");
  const legendAxis = legendSvg.append("g").attr("class", "axis").attr("transform", "translate(0,12)");

  const note = root.append("div").attr("class", "view-note");
  const body = root.append("div");

  // --- text box: one block per display sequence, one span per token (built once)
  const textBox = body.append("div").attr("class", "token-text");
  const passages = textBox.selectAll("div.passage").data(data.probeText.sequences).join("div")
    .attr("class", "passage");
  passages.append("div").attr("class", "passage-label").text((_, q) => `Passage ${q + 1}`);
  const spans = passages.append("div").attr("class", "passage-text")
    .selectAll("span")
    .data((_, q) => data.tokens.slice(q * data.probeText.display_len,
      (q + 1) * data.probeText.display_len))
    .join("span")
    .text((t) => showToken(t.text));
  const spanByT = new Map();
  spans.each(function (t) { spanByT.set(t.t, this); });

  // --- lower row: category bars | top triggers
  const lower = body.append("div").attr("class", "token-lower");
  const barsBox = lower.append("div");
  barsBox.append("div").attr("class", "token-subtitle").text("Mean Abs by token category");
  const barsSvg = barsBox.append("svg").attr("width", BAR.W).style("display", "block");
  const trigBox = lower.append("div");
  const trigTitle = trigBox.append("div").attr("class", "token-subtitle");
  const trigNote = trigBox.append("div").attr("class", "view-note");
  const trigList = trigBox.append("ol").attr("class", "trigger-list");

  let current = null;
  let renderId = 0;

  function showMessage(html) {
    current = null;
    body.style("display", "none");
    header.selectAll(".needs-data").style("display", "none");
    note.style("display", null).html(html);
  }

  async function render(s) {
    const id = ++renderId;
    syncMode();
    syncScale();
    hideTooltip();
    const tracked = data.isTracked(s.channel);
    title.text(s.channel == null ? "No channel selected"
      : `Channel ${s.channel} · Layer ${s.layer ?? "–"} · Step ${formatStep(s.step)}`);

    if (s.channel == null) return showMessage("Select a channel in View B.");
    if (!data.tokenViewHooks.includes(s.hook)) {
      return showMessage(`Token data is recorded only for the residual-stream hooks ` +
        `(${data.tokenViewHooks.join(", ")}). Switch the hook to see it.`);
    }
    if (s.layer == null) return showMessage("Select a layer in View B or C.");
    if (!tracked) {
      showMessage(`Channel ${s.channel} has no token data: only these ${data.trackedChannels.length} ` +
        `tracked channels do. Pick one:<div class="chips"></div>`);
      note.select(".chips").selectAll("button")
        .data(d3.sort(data.trackedChannels)).join("button").attr("type", "button")
        .attr("class", "chip").text((c) => c)
        .on("click", (_, c) => state.set({ channel: c }));
      return;
    }

    const [stats, acts, trig] = await Promise.all([
      data.channelStats(s.hook), data.tokenActs(s.step), data.triggers(s.step),
    ]);
    if (id !== renderId) return; // a newer render started while loading
    note.style("display", "none");
    body.style("display", null);
    header.selectAll(".needs-data").style("display", null);

    const values = data.tokenActivations(acts, s.layer, s.hook, s.channel);
    const entry = trig.hooks[s.hook][s.layer][String(s.channel)];
    const shown = (t) => !(s.hidePos0 && t.pos === 0);

    // Deviation baseline: mean over the shown display tokens.
    const shownT = data.tokens.filter(shown).map((t) => t.t);
    const mean = d3.mean(shownT, (t) => values[t]) ?? 0;
    const shade = (t) => (mode === "deviation" ? values[t] - mean : values[t]);

    // Scale: the channel's largest |x| over all steps at this layer, or this step's tokens.
    let maxAbs;
    if (scaleMode === "training") {
      const stat = s.hidePos0 ? "max_abs_nopos0" : "max_abs";
      maxAbs = d3.max(data.channelSeries(stats, s.hook, s.layer, stat, s.channel));
    } else {
      maxAbs = d3.max(shownT, (t) => Math.abs(shade(t)));
    }
    maxAbs = maxAbs > 0 ? maxAbs : 1;
    const color = divergingScale(maxAbs);
    current = { values, mean, shade, color, s };

    drawLegend(color, maxAbs);
    drawText(color, shown, shade);
    drawBars(entry.category_mean_abs, s, scaleMode === "training" ? maxAbs : null);
    drawTriggers(entry.top, s, color);
  }

  function drawLegend(color, maxAbs) {
    legendGrad.selectAll("stop").data(d3.range(0, 1.0001, 0.125)).join("stop")
      .attr("offset", (t) => t).attr("stop-color", (t) => color(-maxAbs + 2 * maxAbs * t));
    legendLabel.text(mode === "deviation" ? "Deviation from mean" : "Activation value");
    const x = d3.scaleLinear().domain([-maxAbs, maxAbs]).range([14, LEGEND_W - 14]);
    legendAxis.call(d3.axisBottom(x).tickValues([-maxAbs, 0, maxAbs])
      .tickFormat(d3.format(".2~s")).tickSize(3).tickSizeOuter(0));
  }

  function drawText(color, shown, shade) {
    spans
      .classed("masked", (t) => !shown(t))
      .style("background", (t) => (shown(t) ? color(shade(t.t)) : null))
      .style("color", (t) => {
        if (!shown(t)) return null;
        return d3.lab(color(shade(t.t))).l < 55 ? "#fff" : null; // keep text legible on dark cells
      });
  }

  function drawBars(means, s, fixedMax) {
    const cats = data.categories.filter((c) => !(s.hidePos0 && c === "pos0"));
    const h = cats.length * BAR.rowH;
    barsSvg.attr("viewBox", `0 0 ${BAR.W} ${h + 4}`).attr("height", h + 4);
    const y = d3.scaleBand().domain(cats).range([2, h + 2]).paddingInner(0.25);
    const max = fixedMax ?? d3.max(cats, (c) => means[c]) ?? 1;
    const x = d3.scaleLinear().domain([0, max > 0 ? max : 1]).range([0, BAR.W - BAR.left - BAR.right])
      .clamp(true);
    const row = barsSvg.selectAll("g.bar").data(cats, (c) => c).join((enter) => {
      const g = enter.append("g").attr("class", "bar");
      g.append("text").attr("class", "bar-label").attr("x", BAR.left - 6).attr("text-anchor", "end")
        .attr("dy", "0.35em");
      g.append("rect").attr("x", BAR.left).attr("rx", 2);
      g.append("text").attr("class", "bar-value").attr("dy", "0.35em");
      return g;
    });
    row.select(".bar-label").attr("y", (c) => y(c) + y.bandwidth() / 2)
      .text((c) => CATEGORY_LABELS[c] ?? c);
    row.select("rect").attr("y", (c) => y(c)).attr("height", y.bandwidth())
      .attr("width", (c) => x(means[c])).attr("fill", (c) => categoryColor(data.categories, c));
    row.select(".bar-value").attr("y", (c) => y(c) + y.bandwidth() / 2)
      .attr("x", (c) => BAR.left + x(means[c]) + 4).text((c) => d3.format(".3~r")(means[c]));
  }

  function drawTriggers(top, s, color) {
    const rows = top.filter((r) => !(s.hidePos0 && r.pos === 0));
    trigTitle.text(`Top ${rows.length} tokens by Abs value (all ${data.manifest.probe.n_eval} ` +
      "eval sequences)");
    trigNote.text("Location is sequence:position. P = a passage shown above; click it to jump there.");
    const maxAbs = d3.max(rows, (r) => Math.abs(r.value)) || 1;
    const items = trigList.selectAll("li").data(rows).join((enter) => {
      const li = enter.append("li");
      li.append("code").attr("class", "trigger-token");
      li.append("span").attr("class", "trigger-bar").append("span");
      li.append("span").attr("class", "trigger-value");
      li.append("span").attr("class", "trigger-where");
      return li;
    });
    const tAt = (r) => r.seq * data.probeText.display_len + r.pos;
    const inText = (r) => r.seq < data.probeText.sequences.length && r.pos < data.probeText.display_len;
    items.classed("linked", inText)
      .attr("title", (r) => `eval sequence ${r.seq}, position ${r.pos}` +
        (inText(r) ? ` (passage ${r.seq + 1}): click to show it in the text` : ""))
      .on("click", (_, r) => inText(r) && flashToken(tAt(r)));
    items.select(".trigger-token").text((r) => quoteToken(r.text));
    items.select(".trigger-bar span")
      .style("width", (r) => `${(100 * Math.abs(r.value)) / maxAbs}%`)
      .style("background", (r) => color(r.value));
    items.select(".trigger-value").text((r) => d3.format("+.3~r")(r.value));
    items.select(".trigger-where").text((r) => (inText(r) ? `P${r.seq + 1}:${r.pos}` : `${r.seq}:${r.pos}`));
  }

  function flashToken(t) {
    const span = spanByT.get(t);
    if (!span) return;
    const box = textBox.node();
    box.scrollTop = span.offsetTop - box.offsetTop - box.clientHeight / 2;
    span.classList.remove("flash");
    void span.offsetWidth; // restart the animation
    span.classList.add("flash");
  }

  spans
    .on("mousemove", (e, t) => {
      if (!current) return;
      const v = current.values[t.t];
      const dev = mode === "deviation"
        ? `<br>Deviation = ${(v - current.mean).toFixed(2)} (mean ${current.mean.toFixed(2)})` : "";
      showTooltip(e, `<b>Token <code>${escapeHtml(quoteToken(t.text))}</code></b>` +
        `<br>Value = ${v.toFixed(2)}${dev}<br>Category = ${CATEGORY_LABELS[t.category]}` +
        `<br>Passage ${t.seq + 1} · Position ${t.pos}` +
        (current.s.hidePos0 && t.pos === 0 ? "<br>(position 0 hidden)" : ""));
    })
    .on("mouseleave", hideTooltip);

  render(state.get());
  state.subscribe((s, changed) => {
    if (["step", "layer", "hook", "channel", "hidePos0"].some((k) => changed.has(k))) render(s);
  });
}
