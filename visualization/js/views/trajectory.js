// View C: Channel trajectory.  Owner: Track 1.
// state.channel's max_abs over training (x = shared ordinal step axis from scales.js,
// y = log). One line per layer: selected layer in --accent, the rest in --neutral-mark
// (24 lines cannot each get a categorical color). Dashed reference line at 6.
// Only meaningful for residual hooks; otherwise show an explanation.
// Interactions: hover crosshair + tooltip; click line -> state.set({layer}).
import { placeholder } from "./_placeholder.js";

export function createTrajectoryView(el, { data, state }) {
  async function render(s) {
    if (s.channel === null) return placeholder(el, ["Select a channel in View B"]);
    const stats = await data.channelStats(s.hook);
    const series = data.channelSeries(stats, s.hook, s.layer, "max_abs", s.channel);
    placeholder(el, [
      `TODO View C — channel ${s.channel}, ${s.hook}, layer ${s.layer}`,
      `max_abs over steps: ${Array.from(series, (v) => v.toFixed(1)).join(" ")}`,
    ]);
  }
  render(state.get());
  state.subscribe(render);
}
