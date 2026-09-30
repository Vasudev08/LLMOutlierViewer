// View E: Quantization impact at state.step.  Owner: Track 2.
// Scatter, one point per (layer, hook): x = max_over_median (log), y = rel_err_w8a8.
// Hooks are identity -> categorical slots 1-4 in HOOKS order (legend + shape as a
// secondary encoding, since 4 hues on a scatter exceed the all-pairs-safe 3).
// Points animate (d3.transition) when the step changes. d3.brush ->
// state.set({highlighted: [{layer, hook}, ...]}). Tooltip shows a8 vs w8 errors.
import { placeholder } from "./_placeholder.js";

export function createQuantImpactView(el, { data, state }) {
  function render(s) {
    const layer = data.summary(s.step, s.layer, s.hook);
    placeholder(el, [
      `TODO View E — step ${s.step}`,
      `layer ${s.layer} ${s.hook}: max/median=${layer.max_over_median.toFixed(1)}, ` +
        `rel_err_w8a8=${layer.rel_err_w8a8?.toFixed(4)}`,
    ]);
  }
  render(state.get());
  state.subscribe(render);
}
