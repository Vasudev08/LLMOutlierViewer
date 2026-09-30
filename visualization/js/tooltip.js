// One shared tooltip element (#tooltip in index.html).
const el = () => document.getElementById("tooltip");

export function showTooltip(event, html) {
  const t = el();
  t.innerHTML = html;
  t.hidden = false;
  const pad = 12;
  const { innerWidth: W, innerHeight: H } = window;
  const r = t.getBoundingClientRect();
  let x = event.clientX + pad, y = event.clientY + pad;
  if (x + r.width > W) x = event.clientX - r.width - pad;
  if (y + r.height > H) y = event.clientY - r.height - pad;
  t.style.left = `${x}px`;
  t.style.top = `${y}px`;
}

export function hideTooltip() {
  el().hidden = true;
}
