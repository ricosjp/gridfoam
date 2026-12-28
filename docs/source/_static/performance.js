// Render saved summaries entirely in the browser, including offline builds.
document.addEventListener("DOMContentLoaded", () => {
  const root = document.querySelector(".gf-perf");
  if (!root) return;
  const view = root.dataset.view;
  const runs = window.gridfoamRuns || [];
  const fmt = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });
  const date = (run) => run.started_at.slice(0, 19).replace("T", " ");
  const count = (n, unit) => n + " " + unit + (n === 1 ? "" : "s");
  const workers = p => count(p.cpu_threads, p.solver === "openfoam" ? "rank" : "thread");
  const revision = (run) => (run.commit.slice(0, 10) || "unversioned") + (run.dirty ? "*" : "");
  const engine = (p) => p.solver === "openfoam" ? "OpenFOAM" : p.device.toUpperCase();
  const solve = (p) => p.solve_median_per_step_s * 1000;
  const spread = (p) => p.solve_stddev_s * 1000 / p.n_steps;
  const colors = { CPU: "#1268af", CUDA: "#008979", OpenFOAM: "#b76018", allocation: "#9355ba" };

  function add(parent, tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    parent.append(el);
    return el;
  }

  function table(parent, headers, rows) {
    const container = add(parent, "div", null, "gf-table");
    const table = add(container, "table");
    const header = add(add(table, "thead"), "tr");
    for (const h of headers) add(header, "th", h).scope = "col";
    const body = add(table, "tbody");
    for (const values of rows) {
      const row = add(body, "tr");
      for (const value of values) {
        const cell = add(row, "td");
        cell.append(value);
      }
    }
  }

  function choose(label, items, render) {
    const field = add(root, "label", label);
    const select = add(field, "select");
    for (const [name] of items) select.add(new Option(name));
    const panel = add(root, "div");
    const update = () => {
      panel.replaceChildren();
      render(panel, items[select.selectedIndex][1]);
    };
    select.addEventListener("change", update);
    update();
  }

  function status(run) {
    const failed = run.failed.map(f => [f.solver, f.device, f.resolution].filter(Boolean).join(" "));
    if (failed.length) return "Failed: " + failed.join(", ");
    if (run.skipped.length) return "Skipped: " + run.skipped.join(", ");
    return "Complete";
  }

  if (!runs.length) {
    add(root, "p", "No measurements yet. Run make perf-benchmark locally and rebuild the documentation.", "gf-note");
    return;
  }
  if (view === "overview") {
    const points = runs.flatMap(r => r.results);
    const banner = add(root, "div", null, "gf-stats");
    for (const [name, value] of [["Recorded runs", runs.length], ["Measured points", points.length],
        ["Largest mesh", points.length ? fmt(Math.max(...points.map(p => p.n_cells))) + " cells" : "—"]]) {
      const stat = add(banner, "div");
      add(stat, "small", name);
      add(stat, "strong", value);
    }
    table(root, ["UTC / Run ID", "Backends", "Status"], runs.slice().reverse().map(r => {
      const stamp = document.createElement("div");
      add(stamp, "time", date(r)).dateTime = r.started_at;
      add(stamp, "span", r.run_id, "gf-id");
      const solvers = [...new Set(r.results.map(engine))].join(" / ");
      return [stamp, solvers || "—", status(r) + (r.dirty ? " · modified" : "")];
    }));
    return;
  }

  // A point retains its original record for keyboard and pointer inspection.
  function details({run, p, name, value}, unit) {
    const device = p.device === "cuda" ? p.device_name : run.cpu;
    const version = p.solver === "openfoam" ? run.openfoam_version : "PyTorch " + p.torch_version;
    return [name + " · " + fmt(value) + " " + unit, date(run) + " UTC", revision(run),
      device, version, fmt(p.n_cells) + " cells", workers(p),
      count(p.n_steps, "step"), count(p.rounds, "round"),
      unit === "ms/step" ? "σ " + fmt(spread(p)) + " ms/step" : ""].filter(Boolean).join("  ·  ");
  }

  function chart(parent, points, unit, history = false) {
    const card = add(parent, "div", null, "gf-chart");
    const legend = add(card, "div", null, "gf-legend");
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 640 272");
    svg.setAttribute("aria-label", unit + (history ? " by run" : " by cell count"));
    card.append(svg);
    const info = add(card, "div", null, "gf-detail");
    info.setAttribute("aria-live", "polite");

    function draw(tag, attrs, text) {
      const node = document.createElementNS(ns, tag);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
      if (text != null) node.textContent = text;
      svg.append(node);
      return node;
    }
    const top = Math.max(1, ...points.map(p => p.value)) * 1.06;
    const tick = 10 ** Math.floor(Math.log10(top / 4)) / 2;
    const max = 4 * tick * Math.ceil(top / (4 * tick));
    const xs = [...new Set(points.map(p => p.x))].sort((a, b) => a - b);
    const low = xs[0], high = xs.at(-1);
    const x = n => low === high ? 340 : 82 + 505 * (n - low) / (high - low);
    const y = n => 218 - 184 * n / max;
    draw("text", { x: 8, y: 16 }, unit);
    for (let i = 0; i <= 4; i++) {
      const n = i * max / 4;
      draw("line", { x1: 68, x2: 615, y1: y(n), y2: y(n), class: "guide" });
      draw("text", { x: 58, y: y(n) + 4, "text-anchor": "end" }, fmt(n));
    }
    let last = -Infinity;
    for (const n of xs) {
      if (n !== high && (x(n) - last < 74 || x(high) - x(n) < 74)) continue;
      draw("text", { x: x(n), y: 240, "text-anchor": "middle" }, history ? "#"+n : fmt(n));
      last = x(n);
    }
    draw("text", { x: 340, y: 265, "text-anchor": "middle" }, history ? "Run · oldest to newest" : "Cells");

    for (const name of new Set(points.map(p => p.name))) {
      const group = points.filter(p => p.name === name).sort((a, b) => a.x - b.x);
      const color = group[0].color;
      add(legend, "span", name).style.setProperty("--curve", color);
      draw("polyline", { points: group.map(p => [x(p.x), y(p.value)].join(",")).join(" "), stroke: color, fill: "none", "stroke-width": 2.5 });
    }
    for (const item of points) {
      const text = details(item, unit);
      const dot = draw("circle", {cx: x(item.x), cy: y(item.value), r: 5, fill: item.color, tabindex: 0, "aria-label": text});
      const inspect = () => { info.textContent = text; };
      dot.addEventListener("focus", inspect);
      dot.addEventListener("pointerenter", inspect);
      dot.addEventListener("click", inspect);
    }
    info.textContent = details(points.at(-1), unit);
  }

  const complete = runs.filter(r => !r.failed.length && r.results.length);
  const point = (run, p) => ({run, p, x: p.n_cells, value: solve(p), name: engine(p), color: colors[engine(p)]});
  if (view === "history") {
    const series = new Map();
    for (const run of complete) {
      for (const p of run.results) {
        if (!series.has(p.series)) series.set(p.series, []);
        const list = series.get(p.series);
        list.push({...point(run, p), x: list.length + 1});
      }
    }
    if (!series.size) {
      add(root, "p", "No successful measurements yet.", "gf-note");
      return;
    }
    const options = [...series.values()].sort((a, b) => b.length - a.length).map(list => {
      const {p, name} = list.at(-1);
      const label = [name, p.resolution, count(p.n_steps, "step"),
        count(list.length, "run"), workers(p), "Series " + (p.series + 1)];
      return [label.join(" · "), list];
    });
    choose("Workload", options, (panel, list) => {
      chart(panel, list, "ms/step", true);
      const {run, p} = list[0];
      add(panel, "p", [run.platform, "Python " + run.python, "Case " + p.config_id].join(" · "), "gf-meta");
      table(panel, ["UTC", "Commit", "ms/step", "σ (ms)", "Change"], list.map(({run, p, value}, i) => {
        const before = list[i-1]?.value;
        const delta = before && 100 * (value / before - 1);
        const change = before ? (delta > 0 ? "+" : "") + fmt(delta) + "%" : "—";
        return [date(run), revision(run), fmt(value), fmt(spread(p)), delta > 20 ? change + " ↑ Review" : change];
      }).reverse());
    });
    return;
  }

  const memory = view === "memory";
  const matches = p => view === "openfoam" || p.solver === "gridfoam";
  const options = complete.slice().reverse().filter(r => r.results.some(p =>
    view === "openfoam" ? p.solver === "openfoam" : matches(p)
  )).map(r => [date(r) + " UTC · " + revision(r) + " · " + r.run_id.slice(-8), r]);
  if (!options.length) {
    add(root, "p", "No matching runs. Record a sweep with " + (view === "openfoam" ? "OpenFOAM." : "gridfoam."), "gf-note");
    return;
  }
  choose("Measurement", options, (panel, run) => {
    const rows = run.results.filter(matches);
    if (memory) {
      const mib = n => n / 1048576;
      const peaks = rows.flatMap(p => {
        const host = point(run, p);
        const values = [{...host, name: engine(p) + " host RSS", value: mib(p.process_peak_rss_bytes)}];
        if (p.cuda_peak_allocated_bytes != null) values.push({...host, name: "CUDA allocated", value: mib(p.cuda_peak_allocated_bytes), color: colors.allocation});
        return values;
      });
      chart(panel, peaks, "MiB");
      table(panel, ["Backend", "Cells", "Host RSS (MiB)", "CUDA (MiB)"], rows.map(p => [
        engine(p), fmt(p.n_cells), fmt(mib(p.process_peak_rss_bytes)), p.cuda_peak_allocated_bytes == null ? "—" : fmt(mib(p.cuda_peak_allocated_bytes))
      ]));
      return;
    }
    chart(panel, rows.map(p => point(run, p)), "ms/step");
    const speed = view === "speed";
    table(panel, ["Backend", "Root grid", "Cells", "ms/step", speed ? "Speedup" : "Total (s)", "Threads/ranks"], rows.map(p => {
      const cpu = rows.find(q => q.device === "cpu" && q.resolution === p.resolution && q.n_cells === p.n_cells && q.n_steps === p.n_steps);
      const ratio = p.device === "cuda" && cpu && solve(p) > 0 ? fmt(solve(cpu) / solve(p)) + "×" : "—";
      return [engine(p), p.resolution, fmt(p.n_cells), fmt(solve(p)), speed ? ratio : fmt(p.median_s), p.cpu_threads];
    }));
  });
});
