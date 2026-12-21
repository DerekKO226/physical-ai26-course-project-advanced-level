// Results explorer. Successes out of 50 per test (seed 42), from Tables 8 and 9 of the Advanced report.
// Order: in_distribution, ood_color, same_color_2, same_color_1, unmatched_1, unmatched_3. null: not run.
const TESTS = ["in_distribution", "ood_color", "same_color_2", "same_color_1", "unmatched_1", "unmatched_3"];
const N = 50;

const GROUPS = [
  {
    name: "Shared environment",
    rows: [
      { label: "ACT w v1", kind: "plain", s: [23, 17, 1, 0, 0, 0] },
      { label: "ACT w v2", kind: "plain", s: [24, 25, 0, 0, 0, 0] },
      { label: "SmolVLA w v1", kind: "plain", s: [18, 8, 2, 0, 1, 0] },
      { label: "SmolVLA w v2", kind: "plain", s: [41, 15, 0, 0, 0, 0] },
      { label: "SmolVLA + RGB matcher, spaced releases", kind: "explicit", s: [49, 49, 49, 49, 0, 0] },
      { label: "… + rejection", kind: "explicit", s: [49, 49, 49, 47, 24, 39] },
    ],
  },
  {
    name: "ACT's own environment (dataset var)",
    rows: [
      { label: "Plain ACT", kind: "plain", s: [39, 34, 0, 0, null, null] },
      { label: "ACT + BlockMatcher (v1)", kind: "explicit", s: [50, 49, 1, 0, null, null] },
      { label: "ACT + BlockMatcher, counterfactual targets (v2)", kind: "explicit", s: [50, 48, 50, 50, 0, 0] },
    ],
  },
];

// Wilson 95% score interval for k successes out of n.
function wilson(k, n) {
  const z = 1.96;
  const p = k / n;
  const d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

// Bars use the left 78% of the track so the value label fits to the right of every interval.
const SCALE = 78;
const X = (x) => `${x * SCALE}%`;

const pct = (x) => `${Math.round(x * 100)}%`;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function buildChart(chart) {
  chart.replaceChildren();
  for (const group of GROUPS) {
    chart.append(el("div", "group", group.name));
    for (const row of group.rows) {
      const r = el("div", "row");
      r.append(el("div", "label", row.label));
      const track = el("div", "track");
      for (const t of [0.25, 0.5, 0.75, 1]) {
        const g = el("div", "grid");
        g.style.left = X(t);
        track.append(g);
      }
      const bar = el("div", `bar ${row.kind}`);
      const ci = el("div", "ci");
      const value = el("div", "value");
      const na = el("div", "na", "not run");
      const hit = el("div", "hit");
      track.append(bar, ci, value, na, hit);
      r.append(track);
      row.nodes = { bar, ci, value, na, hit };
      chart.append(r);
    }
  }
  const axis = el("div", "axis");
  axis.append(el("div"));
  const ticks = el("div", "ticks");
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    const s = el("span", null, pct(t));
    s.style.left = X(t);
    ticks.append(s);
  }
  axis.append(ticks);
  chart.append(axis);
}

function update(test) {
  for (const group of GROUPS) {
    for (const row of group.rows) {
      const k = row.s[test];
      const { bar, ci, value, na, hit } = row.nodes;
      const run = k !== null;
      for (const e of [bar, ci, value]) e.hidden = !run;
      na.hidden = run;
      if (!run) {
        hit.dataset.tip = `${row.label}\n${TESTS[test]}: not run`;
        continue;
      }
      const p = k / N;
      const [lo, hi] = wilson(k, N);
      bar.style.width = X(p);
      ci.style.left = X(lo);
      ci.style.width = X(hi - lo);
      value.replaceChildren(pct(p), el("span", "count", ` (${k}/${N})`));
      value.style.left = `calc(${X(hi)} + 8px)`;
      hit.dataset.tip = `${row.label}\n${TESTS[test]}: ${pct(p)} (${k}/${N})\n95% interval: ${pct(lo)} to ${pct(hi)}`;
    }
  }
}

function buildTable(container) {
  const table = el("table");
  const head = el("tr");
  head.append(el("th", null, "Policy"));
  for (const t of TESTS) head.append(el("th", "num", t));
  const thead = el("thead");
  thead.append(head);
  const tbody = el("tbody");
  for (const group of GROUPS) {
    const gr = el("tr");
    const gc = el("th", null, group.name);
    gc.colSpan = TESTS.length + 1;
    gr.append(gc);
    tbody.append(gr);
    for (const row of group.rows) {
      const tr = el("tr");
      tr.append(el("td", null, row.label));
      for (const k of row.s) tr.append(el("td", "num", k === null ? "–" : `${k}/${N}`));
      tbody.append(tr);
    }
  }
  table.append(thead, tbody);
  container.append(table);
}

function setupTooltip(explorer, chart, tip) {
  chart.addEventListener("mousemove", (ev) => {
    const target = ev.target.closest(".hit");
    if (!target) {
      tip.hidden = true;
      return;
    }
    tip.textContent = target.dataset.tip;
    tip.style.whiteSpace = "pre-line";
    tip.hidden = false;
    const box = explorer.getBoundingClientRect();
    tip.style.left = `${ev.clientX - box.left + 14}px`;
    tip.style.top = `${ev.clientY - box.top + 14}px`;
  });
  chart.addEventListener("mouseleave", () => (tip.hidden = true));
}

function setupCopy() {
  const button = document.querySelector(".bibtex .copy");
  if (!button) return;
  button.addEventListener("click", async () => {
    const text = document.querySelector(".bibtex code").textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Select and copy";
    }
    setTimeout(() => (button.textContent = "Copy"), 1500);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  const explorer = document.querySelector(".explorer");
  const chart = document.getElementById("chart");
  buildChart(chart);
  buildTable(document.getElementById("results-table"));
  setupTooltip(explorer, chart, document.getElementById("tooltip"));
  setupCopy();

  const tabs = [...document.querySelectorAll(".tabs button")];
  const select = (button) => {
    for (const b of tabs) b.setAttribute("aria-selected", String(b === button));
    const test = Number(button.dataset.test);
    chart.setAttribute("aria-label", `Success rate per policy in ${TESTS[test]}`);
    update(test);
  };
  for (const b of tabs) b.addEventListener("click", () => select(b));
  select(tabs[0]);
});
