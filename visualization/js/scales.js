// The shared step axis. Checkpoints are log-spaced then every 1000 steps, and step 0
// exists, so a linear or log scale is wrong. Every view that plots steps (A, C, and E's
// slider) uses this ordinal scale so they line up.

export function stepScale(steps, range) {
  return d3.scaleBand().domain(steps).range(range).paddingInner(0.08);
}

/** Center x of a step's band (for lines/points on the step axis). */
export function stepCenter(scale, step) {
  return scale(step) + scale.bandwidth() / 2;
}

const TICK_STEPS = [0, 1, 8, 64, 512, 1000, 3000, 10000, 30000, 70000, 143000];

export function stepAxis(scale) {
  const shown = scale.domain().filter((s) => TICK_STEPS.includes(s));
  return d3.axisBottom(scale).tickValues(shown).tickFormat(formatStep).tickSizeOuter(0);
}

export function formatStep(step) {
  return step >= 1000 ? `${d3.format("~g")(step / 1000)}k` : String(step);
}
