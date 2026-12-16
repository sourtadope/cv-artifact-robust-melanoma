/* Project page: demo, figures and tables. No libraries; every number comes from window.DATA (assets/js/data.js). */
(() => {
"use strict";
const D = window.DATA || {};
const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const NS = "http://www.w3.org/2000/svg";
const f2 = x => x.toFixed(2), f3 = x => x.toFixed(3);
const sg = (x, d = 3) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
const pct = x => (x * 100).toFixed(0) + " %";
const ART = { hair: "hair", ruler: "ruler", ink: "ink", dark_corner: "dark corner", gel_bubble: "gel bubbles", patch: "colour patch", patches: "colour patches", gel_border: "gel border", occlusion: "grey boxes (control)" };
const METHOD = {
  erm: { name: "Standard training (ERM)", short: "ERM", color: "--erm" },
  cons_lam1: { name: "Mine, λ = 1", short: "mine", color: "--mine" },
  cons_lam0: { name: "Mine without the consistency term (λ = 0)", short: "mine, λ = 0", color: "--mine" },
  cons_lam5: { name: "Mine, λ = 5", short: "mine, λ = 5", color: "--mine" },
  cons_lam10: { name: "Mine, λ = 10", short: "mine, λ = 10", color: "--mine" },
  epvt: { name: "EPVT (authors' code)", short: "EPVT", color: "--epvt" },
  cons_lam1_without_ruler: { name: "Mine, rulers never synthesised", short: "mine w/o rulers", color: "--mine" },
  cons_lam1_without_dark_corner: { name: "Mine, dark corners never synthesised", short: "mine w/o dark corners", color: "--mine" },
  cons_lam1_without_hair: { name: "Mine, hair never synthesised", short: "mine w/o hair", color: "--mine" },
  occl_lam1: { name: "Control: grey boxes instead of artifacts", short: "grey boxes", color: "--muted" },
  erm_balanced: { name: "ERM with EPVT's balanced sampling", short: "balanced ERM", color: "--muted" },
};
const M = m => METHOD[m] || { name: m, short: m, color: "--muted" };

/* ---------- small helpers ---------- */
function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function text(parent, x, y, s, attrs = {}) { const t = el("text", { x, y, ...attrs }, parent); t.textContent = s; return t; }
const tip = $("tip");
function showTip(evt, html) {
  tip.innerHTML = html; tip.style.opacity = 1;
  const r = tip.getBoundingClientRect();
  let x = evt.clientX + 14, y = evt.clientY + 14;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.style.opacity = 0; };
function hover(node, html) {
  node.addEventListener("pointermove", e => showTip(e, html));
  node.addEventListener("pointerleave", hideTip);
}
function table(container, head, rows, numeric = []) {
  if (!container) return;
  const t = document.createElement("table");
  t.innerHTML = "<thead><tr>" + head.map((h, i) => `<th${numeric.includes(i) ? ' class="n"' : ""}>${h}</th>`).join("") + "</tr></thead><tbody>" +
    rows.map(r => "<tr>" + r.map((c, i) => `<td${numeric.includes(i) ? ' class="n"' : ""}>${c}</td>`).join("") + "</tr>").join("") + "</tbody>";
  container.replaceChildren(t);
}
function svgFor(container, w, h) {
  container.replaceChildren();
  return el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" }, container);
}
const widthOf = c => Math.max(320, Math.min(c.clientWidth || 800, 1100));
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const draws = [];
function onResize(fn) { draws.push(fn); fn(); }
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => draws.forEach(f => f()), 120); });
matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => draws.forEach(f => f()));

/* ---------- show only sections whose data exist ---------- */
document.querySelectorAll("[data-needs]").forEach(n => { if (!D[n.dataset.needs]) n.hidden = true; });
document.querySelectorAll("[data-needs-sens]").forEach(n => { if (!(D.sens && D.sens[n.dataset.needsSens])) n.hidden = true; });

/* ---------- demo: the lens ---------- */
(function demo() {
  if (!D.demo) return;
  const VAR = ["original", "hair", "ruler", "ink", "dark_corner", "gel_bubble", "patch", "occlusion"];
  const file = v => v === "original" ? "orig" : v;
  const rows = [...new Set(D.demo.map(r => r.row))];
  const get = (row, v) => D.demo.find(r => r.row === row && r.variant === v);
  let cur = { row: 1, v: "ruler" };
  const lens = $("lens"), split = $("split");
  // reticle ticks around the lens, like the scale ring of a dermatoscope
  const tk = $("ticks");
  for (let i = 0; i < 72; i++) {
    const a = i / 72 * 2 * Math.PI, long = i % 6 === 0, r1 = 49.2, r2 = long ? 46.6 : 47.8;
    el("line", { x1: 50 + r1 * Math.cos(a), y1: 50 + r1 * Math.sin(a), x2: 50 + r2 * Math.cos(a), y2: 50 + r2 * Math.sin(a),
                 stroke: "#ffffff", "stroke-opacity": long ? .7 : .35, "stroke-width": long ? .45 : .3 }, tk);
  }
  $("thumbs").innerHTML = rows.map(r => `<button type="button" data-row="${r}" aria-label="Image ${r + 1}, ${get(r, "original").label ? "melanoma" : "benign"}"><img src="assets/img/tiles/r${r}_orig.jpg" alt=""></button>`).join("");
  $("chips").innerHTML = VAR.map(v => `<button type="button" data-v="${v}">${v === "original" ? "none" : ART[v]}</button>`).join("");
  split.addEventListener("input", () => lens.style.setProperty("--split", split.value + "%"));
  function meter(k, id, a, o) {
    const p = a[k], p0 = o[k];
    $("p" + id).textContent = f2(p);
    $("f" + id).style.width = (p * 100).toFixed(1) + "%";
    const g = $("g" + id);
    g.style.left = (p0 * 100).toFixed(1) + "%"; g.style.visibility = cur.v === "original" ? "hidden" : "visible";
    const flip = (p > .5) !== (p0 > .5);
    $("d" + id).textContent = cur.v === "original" ? (p > .5 ? "Says melanoma." : "Says benign.")
      : `Was ${f2(p0)}, change ${sg(p - p0, 2)}` + (flip ? `, now says ${p > .5 ? "melanoma" : "benign"}.` : ".");
  }
  function show() {
    const a = get(cur.row, cur.v), o = get(cur.row, "original");
    $("imgBefore").src = `assets/img/tiles/r${cur.row}_orig.jpg`;
    $("imgAfter").src = `assets/img/tiles/r${cur.row}_${file(cur.v)}.jpg`;
    $("imgAfter").alt = `Dermoscopy image ${cur.row + 1}` + (cur.v === "original" ? "" : ` with a synthetic ${ART[cur.v]}`);
    lens.dataset.mode = cur.v === "original" ? "single" : "split";
    $("splitHint").style.visibility = cur.v === "original" ? "hidden" : "visible";
    $("tagR").textContent = "with " + (ART[cur.v] || "");
    $("truth").innerHTML = `Ground truth: <b>${a.label ? "melanoma" : "benign"}</b>`;
    meter("erm", "E", a, o); meter("mine", "M", a, o);
    document.querySelectorAll("#thumbs button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.row === cur.row));
    document.querySelectorAll("#chips button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === cur.v));
  }
  $("thumbs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { cur.row = +b.dataset.row; show(); } });
  $("chips").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { cur.v = b.dataset.v; split.value = 50; lens.style.setProperty("--split", "50%"); show(); } });
  show();
  // method strip (figure 2) from the same tiles
  const strip = $("strip");
  if (strip) strip.innerHTML = ["orig", "mask", "hair", "ruler", "ink", "dark_corner", "gel_bubble", "occlusion"].map(v =>
    `<div><img src="assets/img/tiles/r4_${v}.jpg" alt="${v === "orig" ? "original image" : v === "mask" ? "estimated lesion outline" : "synthetic " + (ART[v] || v)}" loading="lazy">${v === "orig" ? "original" : v === "mask" ? "lesion estimate" : ART[v]}</div>`).join("");
})();

/* ---------- figure 1: trap-set bias explorer ---------- */
(function biasFig() {
  if (!D.bias) return;
  const levels = [...new Set(D.bias.map(b => b.bias))].sort((a, b) => a - b);
  const R = $("biasR"); R.max = levels.length - 1; R.value = levels.length - 1;
  const arts = ["ruler", "dark_corner", "hair"];
  function draw() {
    const lv = levels[+R.value]; $("biasV").textContent = lv.toFixed(1);
    const c = $("biasChart"), W = widthOf(c), rowH = 30, gap = 22, top = 26, left = 120, right = 70;
    const H = top + arts.length * (2 * rowH + gap);
    const s = svgFor(c, W, H), X = v => left + (v + .6) / 1.2 * (W - left - right);
    s.setAttribute("aria-label", `Artifact–melanoma correlation at bias ${lv}`);
    for (const v of [-.6, -.3, 0, .3, .6]) {
      el("line", { x1: X(v), x2: X(v), y1: top - 6, y2: H - 4, class: v === 0 ? "zero" : "grid" }, s);
      text(s, X(v), top - 12, (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1), { "text-anchor": "middle" });
    }
    arts.forEach((a, i) => {
      const y0 = top + i * (2 * rowH + gap);
      text(s, 0, y0 + rowH + 4, ART[a], { class: "strong" });
      ["train", "test"].forEach((part, j) => {
        const r = D.bias.find(b => b.bias === lv && b.part === part), v = r[a], y = y0 + j * rowH + 6;
        text(s, left - 10, y + 13, part, { "text-anchor": "end" });
        const x0 = X(0), x1 = X(v);
        const bar = el("rect", { x: Math.min(x0, x1), y, width: Math.max(2, Math.abs(x1 - x0)), height: rowH - 10, rx: 3, fill: css(v >= 0 ? "--pos" : "--neg") }, s);
        text(s, v >= 0 ? x1 + 6 : x1 - 6, y + 14, sg(v, 2), { "text-anchor": v >= 0 ? "start" : "end", class: "ink" });
        hover(bar, `<b>${ART[a]}, ${part} part</b><br>bias ${lv.toFixed(1)}: correlation ${sg(v, 2)}`);
      });
    });
    table($("biasTable"), ["Artifact", "Part", "Correlation with melanoma"], arts.flatMap(a => ["train", "test"].map(p => [ART[a], p, sg(D.bias.find(b => b.bias === lv && b.part === p)[a], 3)])), [2]);
  }
  R.addEventListener("input", draw);
  onResize(draw);
})();

/* ---------- generic dot plot: groups of rows, each row = one method in one setting ---------- */
function dotplot(container, groups, opt) {
  const W = widthOf(container), narrow = W < 640, left = narrow ? W * .4 : Math.min(270, W * .36), right = 16, top = 30, rowH = 30, groupGap = 34;
  let H = top; groups.forEach(g => { H += groupGap + g.rows.length * rowH; }); H += 44;
  const s = svgFor(container, W, H);
  const [lo, hi] = opt.domain, X = v => left + (v - lo) / (hi - lo) * (W - left - right);
  for (let v = lo; v <= hi + 1e-9; v += opt.step) {
    el("line", { x1: X(v), x2: X(v), y1: top, y2: H - 44, class: "grid" }, s);
    if (!narrow || Math.round(v * 100) % 10 === 0) text(s, X(v), H - 26, v.toFixed(2), { "text-anchor": "middle" });
  }
  if (opt.chance != null && opt.chance >= lo && opt.chance <= hi) {
    el("line", { x1: X(opt.chance), x2: X(opt.chance), y1: top - 8, y2: H - 44, class: "chance" }, s);
    text(s, X(opt.chance) + 5, top - 12, "chance", {});
  }
  if (opt.axis) text(s, left, H - 4, opt.axis, {});
  let y = top;
  groups.forEach(g => {
    y += groupGap;
    text(s, 0, y - 10, g.title, { class: "strong" });
    g.rows.forEach(r => {
      const cy = y + rowH / 2, col = css(M(r.method).color);
      el("line", { x1: left, x2: W - right, y1: y + rowH, y2: y + rowH, class: "grid", "stroke-opacity": .5 }, s);
      text(s, left - 10, cy + 4, narrow && r.short ? r.short : r.label, { "text-anchor": "end", class: "ink", "font-size": narrow ? 12 : 13 });
      if (r.points.length > 1 && !r.points.some(p => p.method)) {
        const m = mean(r.points.map(p => p.x));
        el("line", { x1: X(m), x2: X(m), y1: cy - 10, y2: cy + 10, stroke: col, "stroke-width": 3, "stroke-linecap": "round" }, s);
      }
      r.points.forEach(p => {
        const pc = p.method ? css(M(p.method).color) : col;
        const c = el("circle", { cx: X(Math.max(lo, Math.min(hi, p.x))), cy, r: 5.5, fill: pc, stroke: css("--paper"), "stroke-width": 2, "fill-opacity": r.faint ? .55 : 1 }, s);
        const hit = el("circle", { cx: X(Math.max(lo, Math.min(hi, p.x))), cy, r: 12, class: "hit" }, s);
        hover(hit, p.tip);
        c.setAttribute("aria-hidden", "true");
      });
      y += rowH;
    });
  });
  return s;
}

/* ---------- figure 3: every model at bias 1 ---------- */
const RUNS = (D.runs || []).filter(r => r.bias === 1);
const SETTING = [
  { key: r => r.split_set === "published" && r.backbone === "resnet50" && r.split === 1 && !r.method.includes("without"), title: "ResNet-50, published trap split 1", by: "seed",
    order: ["erm", "cons_lam1", "cons_lam0", "cons_lam5", "cons_lam10", "occl_lam1", "erm_balanced"] },
  { key: r => r.split_set === "published" && r.backbone === "vit_b_16" && r.split === 1, title: "ViT-B/16, published trap split 1", by: "seed", order: ["erm", "cons_lam1", "erm_balanced", "epvt"] },
  { key: r => r.split_set === "published" && r.backbone === "resnet50" && r.split === 1 && r.method.includes("without"), title: "ResNet-50, one artifact type never synthesised", by: "seed",
    order: ["cons_lam1_without_ruler", "cons_lam1_without_dark_corner", "cons_lam1_without_hair"] },
  { key: r => r.split_set === "published" && r.backbone === "resnet50" && r.split > 1, title: "ResNet-50, published trap splits 2–5 (seed 0)", by: "split", order: ["erm", "cons_lam1"] },
  { key: r => r.split_set === "grouped" && r.backbone === "resnet50", title: "ResNet-50, lesion-grouped split 1", by: "seed", order: ["erm", "cons_lam1"] },
];
function groupsFor(metric, settings = SETTING) {
  const out = [];
  for (const st of settings) {
    const rs = RUNS.filter(st.key);
    if (!rs.length) continue;
    const rows = [];
    for (const m of st.order) {
      const pts = rs.filter(r => r.method === m);
      if (!pts.length) continue;
      rows.push({ method: m, label: M(m).name, short: M(m).short, faint: m.includes("without") || /lam(0|5|10)$/.test(m) || m === "occl_lam1" || m === "erm_balanced",
        points: pts.map(r => ({ x: r[metric], tip: `<b>${M(m).name}</b><br>${st.title}${st.by === "split" ? `, split ${r.split}` : ""}, seed ${r.seed}<br>validation AUC ${f3(r.val)}<br>trap-test AUC ${f3(r.test)}` })) });
    }
    out.push({ title: st.title, rows });
  }
  return out;
}
(function resFig() {
  if (!RUNS.length) return;
  let metric = "test";
  const used = [...new Set(RUNS.map(r => M(r.method).color))];
  $("resLegend").innerHTML = [["--erm", "standard training"], ["--mine", "mine (lighter: variants)"], ["--epvt", "EPVT"]]
    .filter(([c]) => used.includes(c)).map(([c, n]) => `<span><span class="swatch" style="background:var(${c})"></span>${n}</span>`).join("");
  function draw() {
    const g = groupsFor(metric);
    const all = g.flatMap(x => x.rows.flatMap(r => r.points.map(p => p.x)));
    const lo = metric === "test" ? Math.min(.40, Math.floor(Math.min(...all) * 20) / 20) : Math.min(.85, Math.floor(Math.min(...all) * 20) / 20);
    const hi = metric === "test" ? Math.max(.65, Math.ceil((Math.max(...all) + .015) * 20) / 20) : 1.0;
    dotplot($("resChart"), g, { domain: [lo, hi], step: .05, chance: .5, axis: metric === "test" ? "AUC on the reversed trap test" : "AUC on validation (same bias as training)" });
    table($("resTable"), ["Setting", "Method", "Run", "Validation AUC", "Trap-test AUC"],
      SETTING.flatMap(st => RUNS.filter(st.key).sort((a, b) => st.order.indexOf(a.method) - st.order.indexOf(b.method) || a.seed - b.seed || a.split - b.split)
        .map(r => [st.title, M(r.method).name, st.by === "split" ? `split ${r.split}` : `seed ${r.seed}`, f3(r.val), f3(r.test)])), [3, 4]);
  }
  document.querySelectorAll("[data-metric]").forEach(b => b.addEventListener("click", () => {
    metric = b.dataset.metric;
    document.querySelectorAll("[data-metric]").forEach(x => x.setAttribute("aria-pressed", x === b));
    draw();
  }));
  onResize(draw);
})();

/* ---------- figure 4: paired differences ---------- */
(function pairFig() {
  const P = (D.pairs || []).filter(p => p.bias === 1 && p.method === "cons_lam1");
  if (!P.length) return;
  const label = p => `${p.backbone === "vit_b_16" ? "ViT-B/16" : "ResNet-50"}, ${p.split_set === "grouped" ? "grouped" : "published"} split ${p.split}, seed ${p.seed}`;
  P.sort((a, b) => (a.backbone > b.backbone) - (a.backbone < b.backbone) || (a.split_set > b.split_set) - (a.split_set < b.split_set) || a.split - b.split || a.seed - b.seed);
  function draw() {
    const c = $("pairChart"), W = widthOf(c), narrow = W < 640, left = narrow ? W * .38 : Math.min(300, W * .42), right = narrow ? 56 : 90, top = 34, rowH = 28, H = top + P.length * rowH + 30;
    const s = svgFor(c, W, H);
    const L = Math.max(.06, Math.ceil(Math.max(...P.map(p => Math.max(Math.abs(p.lo), Math.abs(p.hi)))) * 50) / 50);
    const X = v => left + (v + L) / (2 * L) * (W - left - right);
    for (const v of [-L, -L / 2, 0, L / 2, L]) {
      el("line", { x1: X(v), x2: X(v), y1: top - 8, y2: H - 26, class: v === 0 ? "zero" : "grid" }, s);
      text(s, X(v), H - 8, (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2), { "text-anchor": "middle" });
    }
    text(s, X(-L), top - 16, "mine worse", {}); text(s, X(L), top - 16, "mine better", { "text-anchor": "end" });
    if (narrow) { /* keep tick labels sparse on phones */ }
    P.forEach((p, i) => {
      const cy = top + i * rowH + rowH / 2, col = css("--mine");
      text(s, left - 10, cy + 4, narrow ? `${p.backbone === "vit_b_16" ? "ViT" : "R50"}${p.split_set === "grouped" ? " grouped" : ""}${p.split > 1 ? " split " + p.split : ""}, seed ${p.seed}` : label(p), { "text-anchor": "end", class: "ink", "font-size": narrow ? 12 : 13 });
      el("line", { x1: X(p.lo), x2: X(p.hi), y1: cy, y2: cy, stroke: col, "stroke-width": 2.5, "stroke-linecap": "round" }, s);
      el("circle", { cx: X(p.d), cy, r: 5.5, fill: col, stroke: css("--paper"), "stroke-width": 2 }, s);
      text(s, W - right + 10, cy + 4, sg(p.d), { class: "ink" });
      hover(el("rect", { x: left, y: cy - rowH / 2, width: W - left - right, height: rowH, class: "hit" }, s),
        `<b>${label(p)}</b><br>difference ${sg(p.d)}<br>95 % interval ${sg(p.lo)} to ${sg(p.hi)}`);
    });
    table($("pairTable"), ["Runs", "Mine − ERM", "95 % interval"], P.map(p => [label(p), sg(p.d), `${sg(p.lo)} to ${sg(p.hi)}`]), [1, 2]);
  }
  onResize(draw);
})();

/* ---------- figure 5: sensitivity to synthetic artifacts ---------- */
(function sensFig() {
  if (!D.sens) return;
  const sets = D.sens, ctl = $("sensControls");
  let set = "seed1", held = "without_ruler";
  const NAME = { ERM: "Standard training (ERM)", Consistency: "Mine", all_types: "Mine, all types", without_ruler: "Mine, rulers never synthesised",
    without_dark_corner: "Mine, dark corners never synthesised", without_hair: "Mine, hair never synthesised" };
  const COLOR = { ERM: "--erm" };
  function controls() {
    let h = "";
    if (sets.heldout) h += `<div class="seg" role="group" aria-label="Models"><button data-set="seed1" aria-pressed="${set === "seed1"}">ERM vs mine (seed 1)</button><button data-set="heldout" aria-pressed="${set === "heldout"}">One type held out</button></div>`;
    if (set === "heldout") h += `<div class="seg" role="group" aria-label="Held-out type">${["without_ruler", "without_dark_corner", "without_hair"].map(k =>
      `<button data-held="${k}" aria-pressed="${held === k}">no ${ART[k.replace("without_", "")]}</button>`).join("")}</div>`;
    const ms = models();
    h += `<div class="legend">${ms.map(m => `<span><span class="swatch" style="background:var(${COLOR[m] || "--mine"});opacity:${m.startsWith("without") ? .5 : 1}"></span>${NAME[m] || m}</span>`).join("")}</div>`;
    ctl.innerHTML = h;
    ctl.querySelectorAll("[data-set]").forEach(b => b.onclick = () => { set = b.dataset.set; controls(); draw(); });
    ctl.querySelectorAll("[data-held]").forEach(b => b.onclick = () => { held = b.dataset.held; controls(); draw(); });
  }
  const models = () => set === "seed1" ? ["ERM", "Consistency"] : ["ERM", "all_types", held];
  function draw() {
    const S = sets[set], ms = models(), arts = [...new Set(S.rows.map(r => r.artifact))];
    const c = $("sensChart"), W = widthOf(c), left = W < 640 ? 108 : 150, right = W < 640 ? 34 : 60, top = 30, bh = 12, rowH = ms.length * (bh + 3) + 16;
    const H = top + arts.length * rowH + 24, s = svgFor(c, W, H);
    const L = Math.max(.1, Math.ceil(Math.max(...S.rows.filter(r => ms.includes(r.model)).map(r => Math.abs(r.dp))) * 10) / 10);
    const X = v => left + (v + L) / (2 * L) * (W - left - right);
    for (const v of [-L, -L / 2, 0, L / 2, L]) {
      el("line", { x1: X(v), x2: X(v), y1: top - 6, y2: H - 22, class: v === 0 ? "zero" : "grid" }, s);
      text(s, X(v), H - 6, (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2), { "text-anchor": "middle" });
    }
    text(s, X(-L), top - 14, W < 640 ? "benign" : "towards benign", {}); text(s, X(L), top - 14, W < 640 ? "melanoma" : "towards melanoma", { "text-anchor": "end" });
    const heldArt = set === "heldout" ? held.replace("without_", "") : null;
    arts.forEach((a, i) => {
      const y0 = top + i * rowH + 6;
      text(s, 0, y0 + rowH / 2 - 2, ART[a] || a, { class: a === heldArt ? "strong" : "ink" });
      if (a === heldArt) text(s, 0, y0 + rowH / 2 + 13, "never synthesised", {});
      ms.forEach((m, j) => {
        const r = S.rows.find(x => x.model === m && x.artifact === a); if (!r) return;
        const y = y0 + j * (bh + 3), x0 = X(0), x1 = X(r.dp);
        const bar = el("rect", { x: Math.min(x0, x1), y, width: Math.max(2, Math.abs(x1 - x0)), height: bh, rx: 3, fill: css(COLOR[m] || "--mine"), "fill-opacity": m.startsWith("without") ? .5 : 1 }, s);
        hover(bar, `<b>${NAME[m] || m}</b>, adding ${ART[a] || a}<br>mean change ${sg(r.dp)}<br>mean absolute change ${f3(r.absdp)}<br>decisions flipped ${pct(r.flip)}`);
        if (Math.abs(r.dp) > L * .12) text(s, r.dp >= 0 ? x1 + 5 : x1 - 5, y + bh - 2, sg(r.dp, 2), { "text-anchor": r.dp >= 0 ? "start" : "end", "font-size": 11 });
      });
    });
    $("sensCap").innerHTML = `<b>Figure 5.</b> Mean change of p(melanoma) when one synthetic artifact is added outside the lesion of the ${S.n} trap-test images without any inferred artifact (${S.label}). Hover a bar for the share of decisions that flip at 0.5.`;
    table($("sensTable"), ["Artifact added", "Model", "Mean change", "Mean absolute change", "Decisions flipped"],
      arts.flatMap(a => ms.map(m => S.rows.find(x => x.model === m && x.artifact === a)).filter(Boolean).map(r => [ART[a] || a, NAME[r.model] || r.model, sg(r.dp), f3(r.absdp), pct(r.flip)])), [2, 3, 4]);
  }
  controls();
  onResize(draw);
})();

/* ---------- figure 6: real-artifact subgroups ---------- */
(function subFig() {
  if (!D.sub) return;
  const arts = ["ruler", "dark_corner", "hair", "gel_bubble"];
  const groups = arts.map(a => ({
    title: `${ART[a]} (in ${D.sub.find(r => r.artifact === a && r.present).n.toLocaleString("en")} test images)`,
    rows: [true, false].map(has => ({ method: "erm", label: `${has ? "with" : "without"} ${ART[a]}`,
      points: ["erm", "cons_lam1"].map(m => {
        const r = D.sub.find(x => x.artifact === a && x.present === has && x.method === m);
        return { method: m, x: r.auc, tip: `<b>${M(m).name}</b><br>${has ? "with" : "without"} ${ART[a]}: AUC ${f3(r.auc)}<br>${r.n.toLocaleString("en")} images, mean of 3 seeds` };
      }) }))
  }));
  onResize(() => dotplot($("subChart"), groups, { domain: [.45, .75], step: .05, chance: .5, axis: "trap-test AUC inside the group" }));
  table($("subTable"), ["Artifact", "Present", "Images", "ERM", "Mine"], arts.flatMap(a => [true, false].map(has => {
    const e = D.sub.find(x => x.artifact === a && x.present === has && x.method === "erm"), m = D.sub.find(x => x.artifact === a && x.present === has && x.method === "cons_lam1");
    return [ART[a], has ? "yes" : "no", e.n.toLocaleString("en"), f3(e.auc), f3(m.auc)];
  })), [2, 3, 4]);
})();

/* ---------- figure 7: image source (only when the analysis exists) ---------- */
(function srcFig() {
  const S = D.source; if (!S || !S.parts) return;
  const srcs = ["BCN", "HAM", "MSK"].filter(s => S.parts.some(p => p.source === s));
  const parts = ["train", "test"];
  function draw() {
    const c = $("srcChart"), W = widthOf(c), left = 120, right = 30, top = 30, rowH = 24, gap = 26;
    const H = top + srcs.length * (parts.length * rowH + gap) + 20, s = svgFor(c, W, H);
    const half = (W - left - right - 30) / 2, top_ = Math.max(.5, ...S.parts.map(p => Math.max(p.share, p.mel_rate))) * 1.15;
    const X1 = v => left + v / top_ * half, X2 = v => left + half + 30 + v / top_ * half;
    text(s, left, top - 14, "share of the part", { class: "strong" }); text(s, left + half + 30, top - 14, "melanoma rate", { class: "strong" });
    srcs.forEach((src, i) => {
      const y0 = top + i * (parts.length * rowH + gap);
      text(s, 0, y0 + rowH + 2, src, { class: "strong" });
      parts.forEach((pt, j) => {
        const r = S.parts.find(p => p.source === src && p.part === pt); if (!r) return;
        const y = y0 + j * rowH;
        text(s, left - 10, y + 14, pt, { "text-anchor": "end" });
        const b1 = el("rect", { x: X1(0), y: y + 3, width: Math.max(2, X1(r.share) - X1(0)), height: rowH - 8, rx: 3, fill: css("--ink"), "fill-opacity": pt === "train" ? .85 : .45 }, s);
        text(s, X1(r.share) + 5, y + 15, pct(r.share), { class: "ink", "font-size": 11 });
        const b2 = el("rect", { x: X2(0), y: y + 3, width: Math.max(2, X2(r.mel_rate) - X2(0)), height: rowH - 8, rx: 3, fill: css("--pos"), "fill-opacity": pt === "train" ? 1 : .55 }, s);
        text(s, X2(r.mel_rate) + 5, y + 15, pct(r.mel_rate), { class: "ink", "font-size": 11 });
        const au = pt === "test" && S.auc ? S.auc.filter(a => a.source === src) : [];
        const t = `<b>${src}, ${pt} part</b><br>${r.n.toLocaleString("en")} images (${pct(r.share)})<br>melanoma rate ${pct(r.mel_rate)}<br>rulers ${pct(r.ruler_rate || 0)}, dark corners ${pct(r.dark_corner_rate || 0)}` +
          au.map(a => `<br>${M(a.method).short} AUC inside ${src}: ${f3(a.auc)}`).join("");
        hover(b1, t); hover(b2, t);
      });
    });
    table($("srcTable"), ["Source", "Part", "Images", "Share", "Melanoma rate", "Rulers", "Dark corners"], srcs.flatMap(src => parts.map(pt => {
      const r = S.parts.find(p => p.source === src && p.part === pt); return r ? [src, pt, r.n.toLocaleString("en"), pct(r.share), pct(r.mel_rate), pct(r.ruler_rate || 0), pct(r.dark_corner_rate || 0)] : null;
    }).filter(Boolean)), [2, 3, 4, 5, 6]);
  }
  onResize(draw);
})();

/* ---------- figure 8: published vs lesion-grouped ---------- */
(function grpFig() {
  const st = [SETTING[0], SETTING[4]];
  if (!RUNS.some(st[1].key)) return;
  const g = groupsFor("test", [{ ...st[0], title: "Published trap split 1", order: ["erm", "cons_lam1"] }, { ...st[1], title: "Lesion-grouped trap split 1" }]);
  onResize(() => dotplot($("grpChart"), g, { domain: [.40, .65], step: .05, chance: .5, axis: "AUC on the reversed trap test" }));
})();

/* ---------- EPVT note ---------- */
if (D.epvt && $("epvtNote")) {
  const e = D.epvt;
  $("epvtNote").textContent = e.test_auc == null
    ? `EPVT, run from its authors' code, trained for ${e.steps.toLocaleString("en")} steps in ${(e.minutes / 60).toFixed(1)} hours on the same T4 (my method on ViT-B/16: under an hour) and reached a validation AUC of ${f3(e.val_auc_best)}. Its trap-test evaluation is still running and will appear in the figure.`
    : `EPVT, run from its authors' code and told the artifact domain of every training image, trained for ${e.steps.toLocaleString("en")} steps in ${(e.minutes / 60).toFixed(1)} hours on the same T4 (my method on ViT-B/16: under an hour) and reached ${f3(e.test_auc)} on the trap test, ${sg(e.paired_vs_vit_erm_seed0.diff)} against standard training with the same seed (95 % interval ${sg(e.paired_vs_vit_erm_seed0.ci_lo)} to ${sg(e.paired_vs_vit_erm_seed0.ci_hi)}).`;
}

/* ---------- abstract, citation ---------- */
if (D.abstract) $("abstract").textContent = D.abstract;
$("copyBib")?.addEventListener("click", async e => {
  const t = $("bibtex").childNodes[0].textContent.trim();
  try { await navigator.clipboard.writeText(t); e.target.textContent = "Copied"; } catch { e.target.textContent = "Select and copy"; }
  setTimeout(() => { e.target.textContent = "Copy"; }, 1800);
});
})();
