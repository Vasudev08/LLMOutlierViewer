// View D: Token view.  Owner: Track 1.
// Display text as <span>s, background = colors.divergingScale(signed activation) of
// state.channel at (state.step, state.layer, state.hook). Only tracked channels and
// residual hooks have token data; say so otherwise. Honor state.hidePos0.
// Beside it: bar chart of triggers[...].category_mean_abs (colors.categoryColor),
// and the top-k trigger list. Scrubbing the step slider should feel instant
// (loader caches + prefetchAround).
import { placeholder } from "./_placeholder.js";

export function createTokenView(el, { data, state }) {
  async function render(s) {
    if (!data.tokenViewHooks.includes(s.hook) || !data.isTracked(s.channel)) {
      return placeholder(el, [
        `No token data for hook=${s.hook}, channel=${s.channel}.`,
        `Tracked channels: ${data.trackedChannels.join(", ")}`,
      ]);
    }
    const [acts, trig] = await Promise.all([data.tokenActs(s.step), data.triggers(s.step)]);
    const a = data.tokenActivations(acts, s.layer, s.hook, s.channel);
    const cat = trig.hooks[s.hook][s.layer][String(s.channel)].category_mean_abs;
    placeholder(el, [
      `TODO View D — channel ${s.channel}, layer ${s.layer}, step ${s.step}`,
      `first tokens: ${data.tokens.slice(0, 8).map((t, i) => `${JSON.stringify(t.text)}:${a[i].toFixed(1)}`).join(" ")}`,
      `category mean |x|: ${Object.entries(cat).map(([k, v]) => `${k}=${v.toFixed(2)}`).join(", ")}`,
    ]);
  }
  render(state.get());
  state.subscribe(render);
}
