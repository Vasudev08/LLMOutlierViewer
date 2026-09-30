// App shell: load data, create shared state, wire global controls, mount views.
import { loadDataset } from "./loader.js";
import { createState } from "./state.js";
import { formatStep } from "./scales.js";
import { createEmergenceView } from "./views/emergence.js";
import { createChannelMatrixView } from "./views/channel_matrix.js";
import { createTrajectoryView } from "./views/trajectory.js";
import { createTokenView } from "./views/tokens.js";
import { createQuantImpactView } from "./views/quant_impact.js";

const params = new URLSearchParams(location.search);
const datasetName = params.get("data") ?? "mock";

async function main() {
  let data;
  try {
    data = await loadDataset(datasetName);
  } catch (err) {
    document.getElementById("dataset-label").textContent =
      `Could not load dataset "${datasetName}": ${err.message}. ` +
      (datasetName === "mock" ? "Generate it with `uv run oee mock`." : "");
    throw err;
  }
  const m = data.manifest;
  document.getElementById("dataset-label").textContent =
    `${m.model} · ${data.steps.length} checkpoints · ${data.nLayers} layers` +
    (m.source === "mock" ? " · MOCK DATA" : "");

  const state = createState({
    step: data.steps[data.steps.length - 1],
    stepRange: null,
    layer: Math.floor(data.nLayers / 2),
    hook: "qkv_in",
    channel: data.trackedChannels[0] ?? null,
    hidePos0: false,
    highlighted: [],
  });
  window.__app = { data, state }; // handy in the browser console

  wireControls(data, state);

  const ctx = { data, state };
  const mount = (id, create) => create(document.querySelector(`#${id} .view-body`), ctx);
  mount("view-emergence", createEmergenceView);
  mount("view-matrix", createChannelMatrixView);
  mount("view-trajectory", createTrajectoryView);
  mount("view-tokens", createTokenView);
  mount("view-quant", createQuantImpactView);

  state.subscribe((s, changed) => {
    if (changed.has("step")) data.prefetchAround(s.step);
  });
}

function wireControls(data, state) {
  const hookSelect = d3.select("#hook-select");
  hookSelect
    .selectAll("option")
    .data(data.hooks)
    .join("option")
    .attr("value", (h) => h.name)
    .text((h) => h.name + (h.residual ? "" : " (not residual)"));
  hookSelect.on("change", (e) => state.set({ hook: e.target.value }));

  const slider = d3.select("#step-slider").attr("max", data.steps.length - 1);
  slider.on("input", (e) => state.set({ step: data.steps[+e.target.value] }));

  d3.select("#hide-pos0").on("change", (e) => state.set({ hidePos0: e.target.checked }));

  const sync = (s) => {
    hookSelect.property("value", s.hook);
    slider.property("value", data.stepIndex(s.step));
    d3.select("#step-label").text(formatStep(s.step));
    d3.select("#hide-pos0").property("checked", s.hidePos0);
  };
  sync(state.get());
  state.subscribe(sync);
}

main();
