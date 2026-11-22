// Data colors shared by every view. Theme (surface/text) colors live in style.css.
// Rules: magnitude = one hue light→dark; signed values = blue↔red with gray midpoint;
// categories = fixed slot order (never cycled, never re-assigned when filtering).

const isDark = () =>
  document.documentElement.dataset.theme === "dark" ||
  (document.documentElement.dataset.theme !== "light" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches);

// Sequential blue ramp (100 → 700). In dark mode the ramp is reversed so "near zero"
// recedes into the dark surface and large values are bright.
const BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];

/** Log-scaled magnitude color, e.g. max |x| or kurtosis. domain = [min>0, max]. */
export function magnitudeScale(domain) {
  const ramp = isDark() ? [...BLUE_RAMP].reverse() : BLUE_RAMP;
  const interp = d3.piecewise(d3.interpolateLab, ramp);
  return d3.scaleSequentialLog(interp).domain(domain).clamp(true);
}

/** Signed values (token activations). Symmetric around 0; gray midpoint reads as "nothing",
 *  dark enough to show token boundaries against the panel. */
export function divergingScale(maxAbs) {
  const mid = isDark() ? "#383835" : "#e2e1dc";
  const interp = d3.piecewise(d3.interpolateLab, ["#2a78d6", mid, "#e34948"]);
  return d3.scaleDiverging(interp).domain([-maxAbs, 0, maxAbs]).clamp(true);
}

// Categorical slots (validated order). Token categories always map to the same slot.
const CATEGORICAL_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"];
const CATEGORICAL_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"];
export function categorical(i) {
  return (isDark() ? CATEGORICAL_DARK : CATEGORICAL_LIGHT)[i];
}
export function categoryColor(categories, category) {
  return categorical(categories.indexOf(category));
}

/** Outline for cells above the user's outlier threshold (View B). Orange reads against the
 *  whole blue magnitude ramp. */
export const OUTLIER_OUTLINE = "#f76707";

/** Reference line / threshold color: use CSS var so it follows the theme. */
export const cssVar = (name) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();
