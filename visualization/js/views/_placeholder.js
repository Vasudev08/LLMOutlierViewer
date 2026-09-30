// Temporary helper for view stubs: prints what a view will draw. Delete once all views are real.
export function placeholder(el, lines) {
  d3.select(el).selectAll("pre.placeholder").data([0]).join("pre")
    .attr("class", "placeholder")
    .text(lines.join("\n"));
}
