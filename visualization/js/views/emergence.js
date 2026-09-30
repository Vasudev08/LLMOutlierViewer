// View A: Emergence overview.  Owner: Track 2.
// Heatmap: x = step (scales.stepScale, ordinal), y = layer, color = kurtosis
// (colors.magnitudeScale, log) for state.hook. Below it, sharing the x-axis, a separate
// small line chart of ppl_ratio (its own y-axis; never a dual axis on the heatmap).
// Interactions: click cell -> state.set({step, layer}); brushX -> state.set({stepRange}).
// Highlight rows listed in state.highlighted (from View E).
import { placeholder } from "./_placeholder.js";

export function createEmergenceView(el, { data, state }) {
  function render(s) {
    const k = data.steps.map((step) => data.summary(step, s.layer, s.hook).kurtosis);
    placeholder(el, [
      `TODO View A — hook=${s.hook}, selected step=${s.step}, layer=${s.layer}`,
      `kurtosis over steps at layer ${s.layer}: ${k.map((v) => v.toFixed(1)).join(" ")}`,
      `ppl_ratio at step ${s.step}: ${data.summaryAt(s.step).ppl_ratio?.toFixed(3)}`,
    ]);
  }
  render(state.get());
  state.subscribe(render);
}
