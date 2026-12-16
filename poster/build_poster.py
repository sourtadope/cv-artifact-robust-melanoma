"""Builds the A1 portrait poster (poster.html -> poster.pdf) from the same result files as the paper and the site.

    python poster/build_poster.py            # needs playwright + chromium for the PDF
Every number on the poster is read from site/assets/js/data.js, results/ and results/ablations/.
"""
import base64
import glob
import json
import os
import statistics as st

import segno

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "poster")
s = open(os.path.join(ROOT, "site/assets/js/data.js")).read()
D = json.loads(s[s.index("{"): s.rstrip().rstrip(";").rindex("}") + 1])
ABL = os.path.join(ROOT, "results/ablations")

GITHUB = "https://github.com/sourtadope/cv-artifact-robust-melanoma"
DEMO = "http://169.58.187.37:8080/melanoma/"
C = dict(erm="#9a5530", mine="#5b3fc4", epvt="#008a7a", ink="#1c1e21", muted="#5d6168", rule="#c9cec9",
         wash="#eef0ed", navy="#14284b", ctrl="#7b7f86")
FONT = "'Plex Sans', sans-serif"
NUM = "'Source Serif', serif"


def b64(path, mime):
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def font_face():
    out = []
    for fam, f, w, sty in [("Plex Sans", "ibm-plex-sans-latin-400-normal", 400, "normal"),
                           ("Plex Sans", "ibm-plex-sans-latin-400-italic", 400, "italic"),
                           ("Plex Sans", "ibm-plex-sans-latin-600-normal", 600, "normal"),
                           ("Plex Sans", "ibm-plex-sans-latin-700-normal", 700, "normal"),
                           ("Source Serif", "source-serif-4-latin-400-normal", 400, "normal"),
                           ("Source Serif", "source-serif-4-latin-400-italic", 400, "italic"),
                           ("Source Serif", "source-serif-4-latin-600-normal", 600, "normal")]:
        src = b64(os.path.join(ROOT, f"site/assets/fonts/{f}.woff2"), "font/woff2")
        out.append(f"@font-face{{font-family:'{fam}';src:url({src}) format('woff2');font-weight:{w};font-style:{sty}}}")
    return "\n".join(out)


def qr(url):
    return segno.make(url, error="m").svg_inline(scale=7, dark=C["navy"], border=0)


def txt(x, y, t, size=26, anchor="start", fill=None, weight=400, family=FONT, extra=""):
    if family == NUM:
        t = str(t).replace("-", "\u2212")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill or C["ink"]}" '
            f'font-weight="{weight}" font-family="{family}" {extra}>{t}</text>')


# ---------------------------------------------------------------- data
def runs(method, backbone, split_set="published", split=1):
    return [r for r in D["runs"] if r["method"] == method and r["backbone"] == backbone and r["split_set"] == split_set
            and r["split"] == split and r["bias"] == 1.0]


def ablation_runs():
    """Rows from the two control notebooks, if their results are in (results/ablations/runs.csv)."""
    p = os.path.join(ABL, "runs.csv")
    if not os.path.exists(p):
        return {}
    import csv
    rows = list(csv.DictReader(open(p)))
    out = {}
    for r in rows:
        out.setdefault((r["method"], r["backbone"]), []).append(dict(val=float(r["best_val_auc"]), test=float(r["test_auc"]),
                                                                     seed=int(r["seed"])))
    return out


def ablation_pairs():
    p = os.path.join(ABL, "paired.csv")
    if not os.path.exists(p):
        return []
    import csv
    return [dict(r, d=float(r["d"]), lo=float(r["lo"]), hi=float(r["hi"]), seed=int(r["seed"])) for r in csv.DictReader(open(p))]


AR = ablation_runs()
AP = ablation_pairs()


# ---------------------------------------------------------------- chart 1: every model, validation vs trap test
def chart_models(W=655):
    rows = [("ResNet-50", None, None),
            ("ERM", runs("erm", "resnet50"), C["erm"]),
            ("Mine", runs("cons_lam1", "resnet50"), C["mine"])]
    for key, label in [(("cons_lam0", "resnet50"), "λ = 0"), (("occl_lam1", "resnet50"), "Grey boxes"),
                       (("erm_balanced", "resnet50"), "Balanced ERM")]:
        if key in AR:
            rows.append((label, AR[key], C["ctrl"]))
    rows += [("ViT-B/16", None, None),
             ("ERM", runs("erm", "vit_b_16"), C["erm"]),
             ("Mine", runs("cons_lam1", "vit_b_16"), C["mine"])]
    if ("erm_balanced", "vit_b_16") in AR:
        rows.append(("Balanced ERM", AR[("erm_balanced", "vit_b_16")], C["ctrl"]))
    rows.append(("EPVT", runs("epvt", "vit_b_16"), C["epvt"]))
    L, R, top, rh, gh = 190, 16, 96, 46, 44
    x0, x1 = 0.45, 1.0
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    o = []
    o.append(f'<circle cx="11" cy="24" r="10" fill="{C["ink"]}"/>' + txt(28, 32, "trap test", 23))
    o.append(f'<circle cx="160" cy="24" r="9" fill="#fff" stroke="{C["ink"]}" stroke-width="3"/>' + txt(177, 32, "validation (same bias as training)", 23))
    o.append(f'<line x1="11" x2="11" y1="52" y2="74" stroke="{C["ink"]}" stroke-width="4"/>' + txt(28, 70, "mean of seeds (trap test)", 23))
    yy = top
    for label, rr, col in rows:
        if rr is None:
            o.append(txt(0, yy + 32, label, 24, weight=700))
            yy += gh
            continue
        cy = yy + rh / 2
        o.append(txt(0, cy + 8, label, 24, fill=col if col != C["ctrl"] else C["ink"], weight=600))
        o.append(f'<line x1="{L}" x2="{W-R}" y1="{cy}" y2="{cy}" stroke="{C["wash"]}" stroke-width="2"/>')
        for r in rr:
            o.append(f'<circle cx="{X(r["val"]):.1f}" cy="{cy}" r="9" fill="#fff" stroke="{col}" stroke-width="3"/>')
        for r in rr:
            o.append(f'<circle cx="{X(r["test"]):.1f}" cy="{cy}" r="10" fill="{col}" fill-opacity="0.85" stroke="#fff" stroke-width="1.5"/>')
        m = st.mean(r["test"] for r in rr)
        o.append(f'<line x1="{X(m):.1f}" x2="{X(m):.1f}" y1="{cy-18}" y2="{cy+18}" stroke="{col}" stroke-width="4"/>')
        o.append(txt(X(max(r["test"] for r in rr)) + 16, cy + 8, f"{m:.3f}", 22, "start", col, 600, NUM))
        yy += rh
    yb = yy + 8
    for v in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        dash = "stroke-dasharray='6 5'" if v == 0.5 else ""
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top}" y2="{yb}" stroke="{C["muted"] if v == 0.5 else C["rule"]}" stroke-width="1.5" {dash}/>')
        o.append(txt(X(v), yb + 28, f"{v:.1f}", 22, "middle", C["muted"], family=NUM))
    o.append(txt(X(0.5) + 6, top + 4, "chance", 20, "start", C["muted"]))
    o.append(txt((L + W - R) / 2, yb + 56, "ROC-AUC, trap split 1, bias 1; one dot per seed", 22, "middle", C["muted"]))
    return f'<svg viewBox="0 0 {W} {yb + 64}" width="100%" role="img" aria-label="Validation and trap-test AUC of every model">' + "\n".join(o) + "</svg>"


# ---------------------------------------------------------------- chart 2: paired differences
def chart_pairs(W=655):
    P = [p for p in D["pairs"] if p["bias"] == 1.0]
    rows = []
    for p in P:
        if p["method"] == "cons_lam1" and p["split_set"] == "published" and p["backbone"] == "resnet50" and p["split"] == 1:
            rows.append((f"ResNet, seed {p['seed']}", p, C["mine"]))
    for p in P:
        if p["method"] == "cons_lam1" and p["split_set"] == "published" and p["backbone"] == "resnet50" and p["split"] > 1:
            rows.append((f"ResNet, split {p['split']}", p, C["mine"]))
    for p in P:
        if p["method"] == "cons_lam1" and p["backbone"] == "vit_b_16":
            rows.append((f"ViT, seed {p['seed']}", p, C["mine"]))
    L, R, top, rh = 170, 16, 56, 29
    x0, x1 = -0.06, 0.06
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    H = top + rh * len(rows) + 72
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Paired AUC differences to ERM">']
    yb = top + rh * len(rows)
    for v in [-0.05, -0.025, 0, 0.025, 0.05]:
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-10}" y2="{yb}" stroke="{C["ink"] if v == 0 else C["rule"]}" stroke-width="{2.5 if v == 0 else 1.5}"/>')
        o.append(txt(X(v), yb + 30, f"{v:+.3f}".rstrip("0") if v else "0", 21, "middle", C["muted"], family=NUM))
    o.append(txt(X(0) - 12, top - 24, "← ERM better", 22, "end", C["erm"], 600))
    o.append(txt(X(0) + 12, top - 24, "mine better →", 22, "start", C["mine"], 600))
    for i, (label, p, col) in enumerate(rows):
        cy = top + rh * i + rh / 2
        o.append(txt(0, cy + 8, label, 22))
        o.append(f'<line x1="{X(p["lo"]):.1f}" x2="{X(p["hi"]):.1f}" y1="{cy}" y2="{cy}" stroke="{col}" stroke-width="5" stroke-linecap="round"/>')
        o.append(f'<circle cx="{X(p["d"]):.1f}" cy="{cy}" r="9" fill="{col}"/>')
    o.append(txt((L + W - R) / 2, yb + 60, "AUC difference to ERM, 95 % bootstrap CI", 22, "middle", C["muted"]))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- chart 3: sensitivity incl. held-out types
def chart_sens(W=655):
    import csv
    S = {(r["model"], r["artifact"]): float(r["mean_dp"]) for r in csv.DictReader(open(os.path.join(ROOT, "results/overnight/sensitivity_heldout.csv")))}
    groups = [("ruler", "Ruler"), ("dark_corner", "Dark corner"), ("hair", "Hair")]
    bars = [("ERM", "ERM", C["erm"]), ("all_types", "Mine", C["mine"]),
            (None, "Mine, type held out", "#a998e6")]
    L, R, top, bh, gap = 150, 16, 62, 24, 18
    x0, x1 = -0.34, 0.40
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    H = top + len(groups) * (3 * bh + gap) + 60
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Change of melanoma probability when one synthetic artifact is added">']
    lx = 0
    for _, lab, col in bars:
        o.append(f'<rect x="{lx}" y="10" width="24" height="24" fill="{col}"/>' + txt(lx + 32, 30, lab, 22))
        lx += 32 + len(lab) * 11.5 + 28
    yb = top + len(groups) * (3 * bh + gap) - gap + 10
    for v in [-0.3, -0.15, 0, 0.15, 0.3]:
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-14}" y2="{yb}" stroke="{C["ink"] if v == 0 else C["rule"]}" stroke-width="{2.5 if v == 0 else 1.5}"/>')
        o.append(txt(X(v), yb + 30, f"{v:+.2f}".replace(".30", ".3") if v else "0", 21, "middle", C["muted"], family=NUM))
    y = top
    for key, lab in groups:
        o.append(txt(0, y + 1.5 * bh + 8, lab, 24, weight=600))
        for model, _, col in bars:
            m = model or f"without_{key}"
            v = S[(m, key)]
            a, b = sorted([X(0), X(v)])
            o.append(f'<rect x="{a:.1f}" y="{y+4}" width="{max(b-a, 2):.1f}" height="{bh-8}" fill="{col}"/>')
            tx = X(v) + (10 if v >= 0 else -10)
            o.append(txt(tx, y + bh / 2 + 8, f"{v:+.2f}", 21, "start" if v >= 0 else "end", C["ink"], 600, NUM))
            y += bh
        y += gap
    o.append(txt((L + W - R) / 2, yb + 60, "mean change of p(melanoma), 132 test images", 22, "middle", C["muted"]))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- chart 4: archive melanoma rate, train vs test
def chart_source(W=655):
    P = {(p["part"], p["source"]): p for p in D["source"]["parts"]}
    names = [("BCN", "BCN, Barcelona"), ("HAM", "HAM, Vienna"), ("MSK", "MSK, New York")]
    L, R, top, rh = 200, 24, 66, 52
    X = lambda v: L + v / 0.4 * (W - L - R)
    yb = top + rh * len(names)
    o = [f'<svg viewBox="0 0 {W} {yb + 70}" width="100%" role="img" aria-label="Melanoma rate of each archive in training and test">']
    o.append(f'<circle cx="{L+10}" cy="30" r="12" fill="#fff" stroke="{C["ink"]}" stroke-width="3"/>' + txt(L + 32, 38, "training part", 22))
    o.append(f'<circle cx="{L+230}" cy="30" r="12" fill="{C["ink"]}"/>' + txt(L + 252, 38, "trap-test part", 22))
    for v in [0, 0.1, 0.2, 0.3, 0.4]:
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top}" y2="{yb}" stroke="{C["rule"]}" stroke-width="1.5"/>')
        o.append(txt(X(v), yb + 30, f"{int(v*100)} %", 21, "middle", C["muted"], family=NUM))
    for i, (k, lab) in enumerate(names):
        cy = top + rh * i + rh / 2
        a, b = P[("train", k)]["mel_rate"], P[("test", k)]["mel_rate"]
        o.append(txt(0, cy + 8, lab, 23))
        o.append(f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{cy}" y2="{cy}" stroke="{C["muted"]}" stroke-width="4"/>')
        o.append(f'<circle cx="{X(a):.1f}" cy="{cy}" r="12" fill="#fff" stroke="{C["ink"]}" stroke-width="3"/>')
        o.append(f'<circle cx="{X(b):.1f}" cy="{cy}" r="12" fill="{C["ink"]}"/>')
        o.append(txt(X(a), cy - 18, f"{a*100:.0f} %", 21, "middle", C["muted"], family=NUM))
        o.append(txt(X(b), cy - 18, f"{b*100:.0f} %", 21, "middle", C["ink"], 600, NUM))
    o.append(txt((L + W - R) / 2, yb + 60, "share of melanomas per archive", 22, "middle", C["muted"]))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- hero: real predictions on edited pixels
def demo(row, variant):
    return next(x for x in D["demo"] if x["row"] == row and x["variant"] == variant)


def tile(row, variant, caption):
    fname = "orig" if variant == "original" else variant
    img = b64(os.path.join(ROOT, f"site/assets/img/tiles/r{row}_{fname}.jpg"), "image/jpeg")
    d = demo(row, variant)
    bars = ""
    for k, lab, col in [("erm", "ERM", C["erm"]), ("mine", "Mine", C["mine"])]:
        v = d[k]
        bars += (f'<div class="bar"><span class="bl">{lab}</span><span class="track"><span class="fill" style="width:{v*100:.1f}%;background:{col}"></span>'
                 f'<span class="thr"></span></span><span class="bv">{v:.2f}</span></div>')
    return f'<figure class="tile"><img src="{img}" alt="{caption}"><figcaption>{caption}</figcaption>{bars}</figure>'


def ablation_text():
    """Results paragraph for the controls, written only from results/ablations/."""
    if not AR:
        return "<p class='note'>Controls (λ = 0, grey boxes, EPVT's sampling without prompts) are running; results will be added here.</p>"
    def mean_sd(key):
        v = [r["test"] for r in AR.get(key, [])]
        if not v:
            return None
        return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v))
    parts = []
    for key, lab in [(("cons_lam0", "resnet50"), "artifacts without the consistency term (λ = 0)"),
                     (("occl_lam1", "resnet50"), "grey boxes instead of artifacts"),
                     (("erm_balanced", "resnet50"), "ERM with EPVT's domain-balanced sampling, ResNet-50"),
                     (("erm_balanced", "vit_b_16"), "the same with ViT-B/16")]:
        m = mean_sd(key)
        if m:
            parts.append(f"{lab}: <b>{m[0]:.3f}</b>" + (f" ± {m[1]:.3f} ({m[2]} seeds)" if m[2] > 1 else " (1 seed)"))
    return "<p>Trap-test AUC of the controls: " + "; ".join(parts) + ".</p>"


def build():
    erm_r, mine_r = runs("erm", "resnet50"), runs("cons_lam1", "resnet50")
    erm_v, mine_v = runs("erm", "vit_b_16"), runs("cons_lam1", "vit_b_16")
    ep = D["epvt"]
    ms = lambda rr, k="test": f"{st.mean(r[k] for r in rr):.3f} ± {st.stdev(r[k] for r in rr):.3f}"
    au = D["audit"]
    src_auc = D["source"]["source_only_auc"]
    gal = b64(os.path.join(OUT, "gallery2.jpg"), "image/jpeg")
    css = open(os.path.join(OUT, "poster.css")).read()
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Poster: artifact-robust melanoma classification — Said Tursunkulov</title>
<style>{font_face()}
{css}</style></head><body><main class="poster">

<header>
  <div class="ht">
    <h1>Do synthetic artifact interventions stop melanoma classifiers from relying on artifacts they have never seen?</h1>
    <p class="who"><b>Said Tursunkulov</b> &nbsp;·&nbsp; student ID 230166 &nbsp;·&nbsp; group CS1-23 &nbsp;·&nbsp; Central Asian University, Tashkent
    <br>Computer Vision (4-COV-10-413), final project, December 2026 &nbsp;·&nbsp; lecturer Ibragim Atadjanov &nbsp;·&nbsp; one-member team</p>
  </div>
  <div class="qrs">
    <figure>{qr(GITHUB)}<figcaption>Code (GitHub)</figcaption></figure>
    <figure>{qr(DEMO)}<figcaption>Live demo</figcaption></figure>
  </div>
</header>

<section class="hero">
  <div class="hero-text">
    <h2>One drawing, two answers</h2>
    <p>Real ISIC 2019 lesions; the second copy has one artifact drawn by my synthesiser, away from the lesion.
    Bars: <i>p</i>(melanoma) from two ResNet-50 models trained where rulers and dark corners mostly sit on melanomas; tick = 0.5 threshold.</p>
    <p class="small"><b>Left:</b> drawn hair makes standard training (ERM) drop a confident melanoma to 0.06; my model stays at 0.97.
    <b>Right, failure case:</b> a melanoma both models miss. A drawn ruler lifts ERM to 0.79, right for the wrong reason; my model ignores the ruler and still misses it.</p>
  </div>
  <div class="tiles">
    {tile(2, "original", "Melanoma")}{tile(2, "hair", "+ hair")}
    <div class="sep"></div>
    {tile(1, "original", "Melanoma")}{tile(1, "ruler", "+ ruler")}
  </div>
</section>

<div class="cols three">
<div class="col">
  <section>
    <h2><span class="n">1</span>Problem and question</h2>
    <p>Dermoscopic images contain rulers, ink marks, dark lens corners, gel bubbles and hair. In public data some are more common on melanomas, so classifiers learn them as shortcuts [6].</p>
    <p><b>Input → output:</b> a dermoscopic image (224 × 224 px) → probability of melanoma.</p>
    <p class="q"><b>Research question.</b> Does training with synthetic artifact counterfactuals and a consistency loss reduce shortcut reliance on the artifact trap sets, also for artifact types never synthesised, compared with ERM and EPVT under the same backbone and data?</p>
  </section>
  <section>
    <h2><span class="n">2</span>Prior work and baselines</h2>
    <p><b>Trap sets</b> [2] resample ISIC 2019 so that artifacts go with melanoma in training and with benign lesions in the test part; a model that learned the shortcut fails. I use bias 1, the strongest setting.</p>
    <p><b>EPVT</b> [3], the strongest published method on these sets, learns a prompt per artifact domain and needs each image's artifact labels.
    <b>Gap:</b> robustness without labels, also to artifact types never seen.</p>
    <p><b>Baselines:</b> ERM (identical except the loss) and EPVT (its authors' code).</p>
  </section>
  <section>
    <h2><span class="n">3</span>Method</h2>
    <p>A procedural <b>synthesiser</b> draws six artifact types. It finds the lesion by Otsu thresholding and draws only outside it, so the label cannot change (≈ 5 ms per image).</p>
    <figure><img src="{gal}" alt="Synthetic artifacts on real ISIC images"><figcaption><b>Figure 1.</b> Columns: original, estimated lesion (green), hair, ruler, ink, dark corner, gel bubble, colour patch, grey boxes (control).</figcaption></figure>
    <p>Each training image <i>x</i> gets a partner <i>x′</i>: the same augmented view plus 1–2 artifacts. The loss asks for the right label on both and the same prediction for both:</p>
    <p class="eq">L = CE(<i>f</i>(<i>x</i>), <i>y</i>) + CE(<i>f</i>(<i>x′</i>), <i>y</i>)<br>+ λ · JS(<i>f</i>(<i>x</i>) ‖ <i>f</i>(<i>x′</i>)), &nbsp;λ = 1</p>
    <p class="small">PyTorch: <code>src/artifacts.py</code> (synthesiser), <code>src/train_erm.py</code> (training), <code>src/analysis.py</code> (evaluation).</p>
  </section>
</div>

<div class="col">
  <section>
    <h2><span class="n">4</span>Test setup</h2>
    <ul class="small">
      <li><b>Data:</b> ISIC 2019, trap split 1 at bias 1: 12,359 training, 2,059 validation and <b>6,181 test images (1,123 melanomas)</b>.</li>
      <li><b>Models:</b> ResNet-50 and ViT-B/16 (ImageNet weights), 8 epochs, AdamW, checkpoint chosen on validation; seeds 0–2, plus trap splits 2–5.</li>
      <li><b>Fairness:</b> ERM, my method and the controls share data, backbone, augmentation, epochs and model selection. My method costs 2.6× ERM's training time. EPVT gets extra input (artifact labels) and ran 7.1 h with its own recipe.</li>
      <li><b>Metric:</b> ROC-AUC on the trap test; paired bootstrap (1,000 resamples) against ERM with the same seed.</li>
    </ul>
  </section>
  <section>
    <h2><span class="n">5</span>Results: the shortcut stays</h2>
    <figure>{chart_models()}<figcaption><b>Figure 2.</b> Every model scores ≈ 0.95 on validation and falls close to chance on the reversed trap test. Only EPVT clearly rises.</figcaption></figure>
    <p>ResNet-50, 3 seeds: ERM <b>{ms(erm_r)}</b>, mine <b>{ms(mine_r)}</b>. ViT-B/16: ERM {ms(erm_v)}, mine {ms(mine_v)}.
    EPVT: <b>{ep["test_auc"]:.3f}</b>, {ep["paired_vs_vit_erm_seed0"]["diff"]:+.3f} [{ep["paired_vs_vit_erm_seed0"]["ci_lo"]:.3f}, {ep["paired_vs_vit_erm_seed0"]["ci_hi"]:.3f}] over ViT ERM (1 run).</p>
  </section>
</div>

<div class="col">
  <section>
    <figure>{chart_pairs()}<figcaption><b>Figure 3.</b> My method minus ERM on the same test images. The intervals fall on both sides of zero: the seed and the split matter more than the method.</figcaption></figure>
    {ablation_text()}
  </section>
  <section>
    <h2><span class="n">6</span>Why it fails (1): invariance is learned per type</h2>
    <figure>{chart_sens()}<figcaption><b>Figure 4.</b> One artifact drawn on artifact-free test images. ERM reacts as its training data taught it; my model does not, <i>unless</i> that type was left out of the synthesiser: it learns “ignore these drawings”, not “ignore everything outside the lesion”.</figcaption></figure>
  </section>
  <section>
    <h2><span class="n">7</span>Why it fails (2): the archive flips too</h2>
    <figure>{chart_source()}<figcaption><b>Figure 5.</b> Resampling by artifacts also reshuffles the three archives of ISIC 2019.</figcaption></figure>
    <p class="small">The archive alone ranks the test images with AUC <b>{src_auc:.2f}</b>, a reversed cue, and the models follow it: MSK test images get mean <i>p</i> = 0.44 although 5 % are melanomas.</p>
  </section>
</div>
</div>

<div class="cols bottom">
  <section>
    <h2><span class="n">8</span>A leak in the benchmark</h2>
    <p class="small">ISIC 2019 often holds several photos of one lesion. <b>{au["leak_pct_min"]:.0f}–{au["leak_pct_max"]:.0f} % of trap-test images show a lesion that is also in training</b>, so a model can recognise a mole it has seen. With lesion-grouped splits both models end at chance: ERM 0.499 ± 0.030, mine 0.503 ± 0.042 (3 seeds), against 0.54–0.56 on the published split.</p>
  </section>
  <section>
    <h2><span class="n">9</span>Conclusion</h2>
    <ul class="take small">
      <li>The shortcut is real: 0.95 on validation, 0.50–0.59 on the reversed test.</li>
      <li>My models ignore the drawn artifacts, but the trap test does not improve consistently.</li>
      <li>Reasons: invariance is learned per type, and the archive flips with the artifacts.</li>
      <li>Knowing the artifact labels helps: EPVT reaches 0.70.</li>
    </ul>
  </section>
  <section>
    <h2>Limits and next steps</h2>
    <p class="small">Main comparison on one trap split with 3 seeds, other splits 1 seed; EPVT ran once with half its published batch; artifact labels are inferred and noisy; no external test sets (Derm7pt, PH2 need registration). Next: remove real artifacts by inpainting, control the archive, select models on a debiased validation set.</p>
  </section>
  <section>
    <h2>Sources and AI use</h2>
    <ol class="refs">
      <li>[2] Bissoto et al. Artifact-based domain generalization of skin lesion models. ECCV-W 2022.</li>
      <li>[3] Yan et al. EPVT: environment-aware prompt vision transformer. MICCAI 2023.</li>
      <li>[6] Winkler et al. Surgical skin markings and CNN melanoma recognition. JAMA Dermatol. 2019.</li>
      <li>Reused: ISIC 2019 (CC-BY-NC), trap sets and artifact labels [2], EPVT code [3], torchvision ImageNet weights.</li>
    </ol>
    <p class="ai"><b>Use of AI.</b> I used Claude (Anthropic) extensively: it wrote most of the code, ran the Kaggle experiments and drafted the paper, this poster and the project page. I chose the question and experiments and reviewed all results.</p>
  </section>
</div>

</main></body></html>"""
    open(os.path.join(OUT, "poster.html"), "w").write(html)
    return html


def pdf():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 2245, "height": 3179})
        pg.goto("file://" + os.path.join(OUT, "poster.html"))
        pg.wait_for_timeout(800)
        h = pg.evaluate("document.querySelector('.poster').scrollHeight")
        print("content height px:", h, "(page 3179)")
        pg.pdf(path=os.path.join(OUT, "poster.pdf"), width="594mm", height="841mm", print_background=True,
               margin=dict(top="0", bottom="0", left="0", right="0"))
        pg.screenshot(path=os.path.join(OUT, "poster_preview.png"), full_page=False)
        b.close()


if __name__ == "__main__":
    build()
    pdf()
    print("poster.pdf written")
