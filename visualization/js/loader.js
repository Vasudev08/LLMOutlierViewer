// Loads one dataset directory (format: src/llmoutlierviewer/contract.py). Keep in sync with it.
//
//   const data = await loadDataset("mock");
//   data.summary(3000, 7, "qkv_in").kurtosis
//   const stats = await data.channelStats("qkv_in");          // lazy, cached
//   data.channelVector(stats, "qkv_in", 3000, 7, "max_abs")  // Float32Array [channels]
//   data.channelSeries(stats, "qkv_in", 7, "max_abs", 218)   // Float32Array [steps]
//   const acts = await data.tokenActs(3000);                 // lazy, cached
//   data.tokenActivations(acts, 7, "qkv_in", 218)            // Float32Array [tokens] or null

const SCHEMA_VERSION = 1;

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

async function fetchF32(url, expectedLength) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const arr = new Float32Array(await r.arrayBuffer()); // little-endian on every browser platform
  if (expectedLength !== undefined && arr.length !== expectedLength) {
    throw new Error(`${url}: ${arr.length} floats, expected ${expectedLength}`);
  }
  return arr;
}

export async function loadDataset(name, base = "data") {
  const root = `${base}/${name}`;
  const [manifest, probeText] = await Promise.all([
    fetchJSON(`${root}/manifest.json`),
    fetchJSON(`${root}/probe_text.json`),
  ]);
  if (manifest.schema_version !== SCHEMA_VERSION) {
    throw new Error(`schema_version ${manifest.schema_version}, loader expects ${SCHEMA_VERSION}`);
  }
  return new Dataset(root, manifest, probeText);
}

export class Dataset {
  constructor(root, manifest, probeText) {
    this.root = root;
    this.manifest = manifest;
    this.probeText = probeText;
    this.steps = manifest.steps;
    this.nLayers = manifest.n_layers;
    this.hooks = manifest.hooks; // [{name, module, channels, residual}]
    this.stats = manifest.stats;
    this.trackedChannels = manifest.tracked_channels;
    this.tokenViewHooks = manifest.token_view.hooks;
    this.nTokens = manifest.token_view.n_tokens;
    this.categories = manifest.categories;

    this._stepIndex = new Map(this.steps.map((s, i) => [s, i]));
    this._trackedIndex = new Map(this.trackedChannels.map((c, j) => [c, j]));
    this._cache = new Map(); // url -> Promise
    // Flat token list for View D: [{t, seq, pos, id, text, category}]
    this.tokens = probeText.sequences.flatMap((sq, q) =>
      sq.tokens.map((text, pos) => ({
        t: q * probeText.display_len + pos,
        seq: sq.seq, pos, id: sq.ids[pos], text, category: sq.categories[pos],
      })),
    );
  }

  hook(name) { return this.hooks.find((h) => h.name === name); }
  stepIndex(step) {
    const i = this._stepIndex.get(step);
    if (i === undefined) throw new Error(`unknown step ${step}`);
    return i;
  }
  isTracked(channel) { return this._trackedIndex.has(channel); }

  // --- scalar summaries (in manifest; synchronous)
  summaryAt(step) { return this.manifest.summaries[this.stepIndex(step)]; }
  summary(step, layer, hook) { return this.summaryAt(step).layers[layer][hook]; }

  // --- per-channel statistics: [step][layer][stat][channel]
  channelStats(hook) {
    const h = this.hook(hook);
    const n = this.steps.length * this.nLayers * this.stats.length * h.channels;
    return this._once(`${this.root}/${this.manifest.channel_stats.files[hook]}`, (u) => fetchF32(u, n));
  }
  _statOffset(hook, stepIdx, layer, stat) {
    const C = this.hook(hook).channels;
    const k = this.stats.indexOf(stat);
    if (k < 0) throw new Error(`unknown stat ${stat}`);
    return ((stepIdx * this.nLayers + layer) * this.stats.length + k) * C;
  }
  /** All channels at one (step, layer, stat). Zero-copy view. */
  channelVector(arr, hook, step, layer, stat) {
    const off = this._statOffset(hook, this.stepIndex(step), layer, stat);
    return arr.subarray(off, off + this.hook(hook).channels);
  }
  /** One channel over all steps at one (layer, stat). */
  channelSeries(arr, hook, layer, stat, channel) {
    const out = new Float32Array(this.steps.length);
    for (let s = 0; s < this.steps.length; s++) {
      out[s] = arr[this._statOffset(hook, s, layer, stat) + channel];
    }
    return out;
  }

  // --- token view: [layer][token_view_hook][tracked][token], one file per step
  tokenActs(step) {
    const n = this.nLayers * this.tokenViewHooks.length * this.trackedChannels.length * this.nTokens;
    const url = `${this.root}/${this.manifest.token_view.acts_pattern.replace("{step}", step)}`;
    return this._once(url, (u) => fetchF32(u, n));
  }
  /** Signed activations of `channel` over the display tokens, or null if not tracked. */
  tokenActivations(arr, layer, hook, channel) {
    const j = this._trackedIndex.get(channel);
    const h = this.tokenViewHooks.indexOf(hook);
    if (j === undefined || h < 0) return null;
    const off = ((layer * this.tokenViewHooks.length + h) * this.trackedChannels.length + j) * this.nTokens;
    return arr.subarray(off, off + this.nTokens);
  }
  triggers(step) {
    const url = `${this.root}/${this.manifest.token_view.triggers_pattern.replace("{step}", step)}`;
    return this._once(url, fetchJSON);
  }
  /** Warm the cache for neighbouring steps so scrubbing feels instant. */
  prefetchAround(step, radius = 2) {
    const i = this.stepIndex(step);
    for (let d = -radius; d <= radius; d++) {
      const s = this.steps[i + d];
      if (s !== undefined) { this.tokenActs(s); this.triggers(s); }
    }
  }

  _once(url, fetcher) {
    if (!this._cache.has(url)) {
      const p = fetcher(url);
      p.catch(() => this._cache.delete(url)); // allow retry after failure
      this._cache.set(url, p);
    }
    return this._cache.get(url);
  }
}
