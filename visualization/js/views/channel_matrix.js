// View B: Channel × layer matrix at state.step.  Owner: Track 1.
// Rows = channels (filtered to those above a threshold in any layer), columns = layers,
// color = max_abs (or max_abs_nopos0 when state.hidePos0), colors.magnitudeScale.
// Use <canvas> for the cells; SVG only for axes/labels. For non-residual hooks, show a
// note that rows are not the same coordinate across layers (no "stripes").
// Interactions: click row -> state.set({channel}); click cell -> also set layer.
import { placeholder } from "./_placeholder.js";

export function createChannelMatrixView(el, { data, state }) {
  async function render(s) {
    const stats = await data.channelStats(s.hook);
    const stat = s.hidePos0 ? "max_abs_nopos0" : "max_abs";
    const v = data.channelVector(stats, s.hook, s.step, s.layer, stat);
    const top = d3.sort(d3.range(v.length), (c) => -v[c]).slice(0, 5);
    placeholder(el, [
      `TODO View B — ${s.hook} at step ${s.step} (${stat})`,
      `layer ${s.layer} top channels: ${top.map((c) => `${c}=${v[c].toFixed(1)}`).join(", ")}`,
    ]);
  }
  render(state.get());
  state.subscribe(render);
}
