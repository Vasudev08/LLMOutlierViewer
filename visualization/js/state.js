// Shared selection state. Views never talk to each other; they read and write this store.
//
//   state.set({ step: 3000, layer: 7 })    // update (only changed keys notify)
//   state.subscribe((s, changed) => { if (changed.has("step")) redraw(s) })
//
// Fields:
//   step          selected checkpoint step (a value from manifest.steps)
//   stepRange     [lo, hi] steps brushed in View A, or null
//   layer         selected layer index, or null
//   hook          selected hook name ("qkv_in", ...)
//   channel       selected channel index, or null
//   hidePos0      use max_abs_nopos0 instead of max_abs; hide position 0 in View D
//   highlighted   [{layer, hook}] brushed in View E (highlight in A/B), or []

export function createState(initial) {
  let current = { ...initial };
  const subscribers = new Set();

  return {
    get: () => current,
    set(patch) {
      const changed = new Set(Object.keys(patch).filter((k) => !Object.is(current[k], patch[k])));
      if (changed.size === 0) return;
      current = { ...current, ...patch };
      for (const fn of subscribers) fn(current, changed);
    },
    subscribe(fn) {
      subscribers.add(fn);
      return () => subscribers.delete(fn);
    },
  };
}
