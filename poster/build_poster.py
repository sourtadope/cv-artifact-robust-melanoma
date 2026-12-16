"""A1 portrait poster in the style of the course template (dark, one hero image, pipeline strip, key numbers).

    python poster/build_poster.py      -> poster/poster.html, poster/poster.pdf, poster/poster.png
Numbers are read from site/assets/js/data.js and results/; the hero and the pipeline use the demo images of the site.
"""
import base64
import csv
import json
import os
import statistics as st
import sys

import cv2
import numpy as np
import segno
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "poster")
sys.path.insert(0, os.path.join(ROOT, "src"))
from artifacts import lesion_mask  # noqa: E402

s = open(os.path.join(ROOT, "site/assets/js/data.js")).read()
D = json.loads(s[s.index("{"): s.rstrip().rstrip(";").rindex("}") + 1])
TILES = os.path.join(ROOT, "site/assets/img/tiles")
GITHUB = "https://github.com/sourtadope/cv-artifact-robust-melanoma"
DEMO = "http://169.58.187.37:8080/melanoma/"
W, HERO = 2245, 1300
CORAL, ERM, MINE, EPVT = "#f4a48e", "#e0976a", "#b3a3ff", "#4fd1bd"


def b64(path):
    mime = {"png": "image/png", "jpg": "image/jpeg", "woff2": "font/woff2"}[path.rsplit(".", 1)[1]]
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def fonts():
    out = []
    for fam, f, w in [("Inter", "inter-latin-400-normal", 400), ("Inter", "inter-latin-500-normal", 500),
                      ("Inter", "inter-latin-600-normal", 600), ("Inter", "inter-latin-700-normal", 700),
                      ("Inter", "inter-latin-800-normal", 800), ("Plex Mono", "ibm-plex-mono-latin-400-normal", 400),
                      ("Plex Mono", "ibm-plex-mono-latin-500-normal", 500)]:
        out.append(f"@font-face{{font-family:'{fam}';src:url({b64(os.path.join(P, 'fonts', f + '.woff2'))}) format('woff2');font-weight:{w}}}")
    return "\n".join(out)


def runs(method, backbone):
    return [r for r in D["runs"] if r["method"] == method and r["backbone"] == backbone and r["split_set"] == "published"
            and r["split"] == 1 and r["bias"] == 1.0]


def demo(row, v):
    return next(x for x in D["demo"] if x["row"] == row and x["variant"] == v)


# ------------------------------------------------------------------ hero geometry (lens = split image, original | + hair)
o = np.asarray(Image.open(f"{TILES}/r2_orig.jpg").convert("RGB"))
hh = np.asarray(Image.open(f"{TILES}/r2_hair.jpg").convert("RGB"))
CX, CY, R = W // 2, 668, 425
SC = 2 * R / o.shape[0]
mp = lambda x, y: (CX - R + x * SC, CY - R + y * SC)
m = lesion_mask(o)
cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cont = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float32)
k = 9
cont_s = np.stack([np.convolve(np.r_[cont[-k:, i], cont[:, i], cont[:k, i]], np.ones(k) / k, mode="same")[k:-k] for i in (0, 1)], 1)
pts = [mp(x, y) for x, y in cont_s[::3]]
d = (np.abs(hh.astype(int) - o.astype(int)).max(axis=2) > 45).astype(np.uint8)
d[:, : o.shape[1] // 2] = 0
n, lab, stt, _ = cv2.connectedComponentsWithStats(cv2.dilate(d, np.ones((3, 3), np.uint8)))
boxes = []
for i in sorted(range(1, n), key=lambda i: -stt[i, 4])[:3]:
    x, y, w, h = stt[i, :4]
    x0, y0 = mp(x - 3, y - 3)
    x1, y1 = mp(x + w + 3, y + h + 3)
    if np.hypot((x0 + x1) / 2 - CX, (y0 + y1) / 2 - CY) < R - 40:
        boxes.append((x0, y0, x1, y1))


def bracket(x0, y0, x1, y1, L=26, col="#e9eef5", sw=3):
    p = []
    for (x, y, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        p.append(f"M{x + dx * L:.0f},{y:.0f} H{x:.0f} V{y + dy * L:.0f}")
    return f'<path d="{" ".join(p)}" fill="none" stroke="{col}" stroke-width="{sw}"/>'


def hero_svg():
    o_ = demo(2, "original")
    h_ = demo(2, "hair")
    g = [f'<svg class="ann" viewBox="0 0 {W} {HERO}" width="{W}" height="{HERO}">']
    g.append(f'<circle cx="{CX}" cy="{CY}" r="{R + 7}" fill="none" stroke="#0d1117" stroke-width="16" opacity=".85"/>')
    g.append(f'<circle cx="{CX}" cy="{CY}" r="{R + 18}" fill="none" stroke="#e9eef5" stroke-width="1.5" opacity=".35"/>')
    for a in range(0, 360, 6):
        t = np.radians(a)
        r0, r1 = R + 24, R + (40 if a % 30 == 0 else 32)
        g.append(f'<line x1="{CX + r0 * np.cos(t):.1f}" y1="{CY + r0 * np.sin(t):.1f}" x2="{CX + r1 * np.cos(t):.1f}" y2="{CY + r1 * np.sin(t):.1f}" stroke="#e9eef5" stroke-width="2" opacity=".45"/>')
    g.append(f'<line x1="{CX}" y1="{CY - R}" x2="{CX}" y2="{CY + R}" stroke="#fff" stroke-width="3" opacity=".9"/>')
    g.append(f'<text x="{CX - 22}" y="{CY - R + 118}" class="mono" text-anchor="end">original</text>')
    g.append(f'<text x="{CX + 22}" y="{CY - R + 118}" class="mono">+ hair</text>')
    dpath = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"
    g.append(f'<path d="{dpath}" fill="none" stroke="{CORAL}" stroke-width="3" stroke-dasharray="2 13" stroke-linecap="round"/>')
    for x, y in pts[::14]:
        g.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{CORAL}"/>')
    lx, ly = min(pts, key=lambda p: p[0])
    g.append(f'<path d="M{lx:.0f},{ly:.0f} L{CX - R - 70},{ly + 140:.0f} H{CX - R - 470}" fill="none" stroke="{CORAL}" stroke-width="2"/>')
    g.append(f'<text x="{CX - R - 470}" y="{ly + 128:.0f}" class="mono coral">lesion mask (Otsu)</text>')
    g.append(f'<text x="{CX - R - 470}" y="{ly + 178:.0f}" class="mono coral dim">artifacts are drawn outside it</text>')
    for (x0, y0, x1, y1) in boxes[:2]:
        g.append(bracket(x0, y0, x1, y1))
    if boxes:
        x0, y0, x1, y1 = boxes[0]
        g.append(f'<rect x="{x0:.0f}" y="{y0 - 44:.0f}" width="14" height="14" fill="#e9eef5"/>')
        g.append(f'<text x="{x0 + 24:.0f}" y="{y0 - 31:.0f}" class="mono">hair</text>')
    x = CX + R + 120
    g.append(f'<path d="M{CX + R + 100},{CY - 110} H{CX + R + 40}" stroke="#e9eef5" stroke-width="2"/>')
    g.append(f'<text x="{x}" y="{CY - 100}" class="mono">p(melanoma) with hair</text>')
    g.append(f'<text x="{x}" y="{CY - 32}" class="read" fill="{ERM}">ERM {h_["erm"]:.2f}</text>')
    g.append(f'<text x="{x}" y="{CY + 34}" class="read" fill="{MINE}">mine {h_["mine"]:.2f}</text>')
    g.append(f'<text x="{x}" y="{CY + 110}" class="mono dim">before: ERM {o_["erm"]:.2f}, mine {o_["mine"]:.2f}</text>')
    g.append(f'<text x="{x}" y="{CY + 156}" class="mono dim">true label: melanoma</text>')
    g.append("</svg>")
    return "\n".join(g)


# ------------------------------------------------------------------ pipeline tiles
def tile_img(name):
    return b64(f"{TILES}/{name}.jpg")


def tile_mask():
    up = cv2.resize(o, (720, 720), interpolation=cv2.INTER_LANCZOS4)
    c = (cont_s * 3).astype(np.int32).reshape(-1, 1, 2)
    sh = cv2.resize((m == 0).astype(np.uint8), (720, 720), interpolation=cv2.INTER_NEAREST).astype(bool)
    ov = up.copy()
    ov[sh] = (ov[sh] * 0.5).astype(np.uint8)
    cv2.polylines(ov, [c], True, (244, 164, 142), 7, cv2.LINE_AA)
    path = os.path.join(P, "assets", "tile_mask.jpg")
    Image.fromarray(ov).save(path, quality=90)
    return b64(path)


def svg_model():
    return f"""<svg viewBox="0 0 360 280" width="100%" height="100%">
<rect width="360" height="280" fill="#1f2834"/>
<g font-family="Plex Mono" font-size="20" fill="#dfe6ef">
<rect x="24" y="52" width="58" height="58" rx="6" fill="none" stroke="#dfe6ef" stroke-width="2"/><text x="53" y="88" text-anchor="middle">x</text>
<rect x="24" y="170" width="58" height="58" rx="6" fill="none" stroke="{CORAL}" stroke-width="2"/><text x="53" y="206" text-anchor="middle" fill="{CORAL}">x′</text>
<path d="M88,81 L140,128 M88,199 L140,152" stroke="#8b97a8" stroke-width="2" fill="none"/>
<path d="M140,96 L206,112 L206,168 L140,184 Z" fill="#33404f" stroke="{MINE}" stroke-width="2"/>
<text x="173" y="146" text-anchor="middle" fill="{MINE}">f</text>
<path d="M210,128 L256,81 M210,152 L256,199" stroke="#8b97a8" stroke-width="2" fill="none"/>
<text x="262" y="87">p</text><text x="262" y="205" fill="{CORAL}">p′</text>
<path d="M300,82 C336,104 336,176 300,198" stroke="#dfe6ef" stroke-width="2" fill="none" stroke-dasharray="4 5"/>
<text x="320" y="146" font-size="18" text-anchor="middle">JS</text>
<text x="180" y="262" text-anchor="middle" font-size="19" fill="#a7b1bf">CE + CE + λ·JS</text>
</g></svg>"""


def svg_test():
    er, mi = runs("erm", "resnet50"), runs("cons_lam1", "resnet50")
    ep = D["epvt"]
    X = lambda v: 80 + (v - 0.45) / (1.0 - 0.45) * 250
    rows = [("ERM", er, ERM), ("mine", mi, MINE), ("EPVT", [{"val": ep["val_auc_best"], "test": ep["test_auc"]}], EPVT)]
    g = ['<svg viewBox="0 0 360 280" width="100%" height="100%"><rect width="360" height="280" fill="#1f2834"/>']
    g.append(f'<line x1="{X(0.5):.0f}" y1="30" x2="{X(0.5):.0f}" y2="214" stroke="#8b97a8" stroke-dasharray="4 5" stroke-width="1.5"/>')
    g.append(f'<text x="{X(0.5) + 6:.0f}" y="42" font-family="Plex Mono" font-size="16" fill="#8b97a8">chance</text>')
    for i, (lab, rr, col) in enumerate(rows):
        y = 78 + i * 52
        v, t = st.mean(r["val"] for r in rr), st.mean(r["test"] for r in rr)
        g.append(f'<line x1="{X(t):.1f}" y1="{y}" x2="{X(v):.1f}" y2="{y}" stroke="{col}" stroke-width="2" opacity=".5"/>')
        g.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="8" fill="none" stroke="{col}" stroke-width="2.5"/>')
        g.append(f'<circle cx="{X(t):.1f}" cy="{y}" r="9" fill="{col}"/>')
        g.append(f'<text x="66" y="{y + 6}" font-family="Plex Mono" font-size="18" fill="{col}" text-anchor="end">{lab}</text>')
    for v in (0.5, 0.75, 1.0):
        g.append(f'<text x="{X(v):.0f}" y="236" font-family="Plex Mono" font-size="16" fill="#8b97a8" text-anchor="middle">{v:g}</text>')
    g.append('<text x="190" y="266" font-family="Plex Mono" font-size="16" fill="#a7b1bf" text-anchor="middle">AUC: ● trap test ○ valid.</text>')
    g.append("</svg>")
    return "\n".join(g)


def qr(url):
    return segno.make(url, error="m").svg_inline(scale=5, dark="#e9eef5", light=None, border=0)


def build():
    er, mi = runs("erm", "resnet50"), runs("cons_lam1", "resnet50")
    ev, et = st.mean(r["val"] for r in er), st.mean(r["test"] for r in er)
    mt = st.mean(r["test"] for r in mi)
    S = {(r["model"], r["artifact"]): float(r["mean_dp"]) for r in csv.DictReader(open(os.path.join(ROOT, "results/overnight/sensitivity_heldout.csv")))}
    ep = D["epvt"]
    steps = [
        (tile_img("r2_orig"), "1", "Dermoscopic image", "ISIC 2019 trap set, bias 1"),
        (tile_mask(), "2", "Lesion mask", "Otsu threshold + safety margin"),
        (tile_img("r2_ruler"), "3", "Synthetic artifact", "6 types, drawn outside the lesion"),
        (None, "4", "Consistency training", "same answer for x and x′<br>ResNet-50 · ViT-B/16"),
        (None, "5", "Trap test", "artifacts reversed<br>6,181 images · ROC-AUC"),
    ]
    tiles = []
    for i, (img, n_, t_, sub) in enumerate(steps):
        inner = f'<img src="{img}" alt="">' if img else (svg_model() if n_ == "4" else svg_test())
        arrow = '<div class="arrow">→</div>' if i < len(steps) - 1 else ""
        tiles.append(f'<div class="step"><div class="frame">{inner}</div><p class="st"><span>{n_}</span> {t_}</p><p class="ss">{sub}</p></div>{arrow}')
    stats = [
        (f"{ev:.2f} → {et:.2f}", "validation vs trap-test AUC<br>of standard training: the shortcut"),
        (f"{mt:.3f} <small>vs {et:.3f}</small>", "trap-test AUC, mine vs ERM;<br>the sign flips across seeds"),
        (f"+{S[('without_ruler', 'ruler')]:.2f} <small>vs +{S[('ERM', 'ruler')]:.2f}</small>", "effect of a drawn ruler on p(melanoma):<br>model never shown rulers vs ERM"),
        (f"{ep['test_auc']:.2f}", "trap-test AUC of EPVT, which<br>is told each image's artifacts"),
    ]
    st_html = "".join(f'<div class="stat"><div class="big">{a}</div><div class="cap">{b}</div></div>' for a, b in stats)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Poster: melanoma artifact shortcuts, Said Tursunkulov</title>
<style>{fonts()}
@page {{ size: 594mm 841mm; margin: 0 }}
* {{ box-sizing: border-box; margin: 0; padding: 0 }}
html, body {{ width: {W}px; background: #27313e; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ font-family: 'Inter', sans-serif; color: #f2f5f9 }}
.poster {{ position: relative; width: {W}px; height: 3179px; overflow: hidden;
  background: linear-gradient(180deg, #2b3646 0%, #27313e 45%, #222b36 100%) }}
.hero {{ position: absolute; inset: 0 0 auto 0; height: {HERO}px;
  background: url({b64(os.path.join(P, 'assets/hero_bg.jpg'))}) center/cover }}
.hero::after {{ content: ""; position: absolute; inset: 0;
  background: linear-gradient(180deg, rgba(31,40,52,.80) 0%, rgba(39,49,62,.70) 45%, rgba(43,54,70,.94) 86%, #2b3646 100%) }}
.lens {{ position: absolute; left: {CX - R}px; top: {CY - R}px; width: {2 * R}px; height: {2 * R}px; border-radius: 50%;
  background: url({b64(os.path.join(P, 'assets/lens.jpg'))}) center/cover; z-index: 1; box-shadow: 0 30px 90px rgba(0,0,0,.45) }}
.ann {{ position: absolute; left: 0; top: 0; z-index: 2 }}
.ann .mono {{ font-family: 'Plex Mono'; font-size: 30px; fill: #e9eef5 }}
.ann .coral {{ fill: {CORAL} }}
.ann .dim {{ opacity: .78; font-size: 27px }}
.ann .read {{ font-family: 'Inter'; font-weight: 700; font-size: 54px }}
.top {{ position: absolute; z-index: 3; left: 118px; right: 118px; top: 104px; display: flex; justify-content: space-between; align-items: flex-start }}
.top img {{ height: 128px }}
.course {{ text-align: right; font-size: 54px; line-height: 1.18; letter-spacing: -.01em }}
.course b {{ font-weight: 600 }} .course span {{ font-weight: 400; color: #e3e8ef }}
.main {{ position: absolute; z-index: 3; left: 0; right: 0; top: 1150px; text-align: center }}
.kicker {{ font-family: 'Plex Mono'; font-weight: 500; font-size: 37px; letter-spacing: .42em; color: #b9c4d3; margin-left: .42em }}
h1 {{ font-weight: 800; font-size: 268px; line-height: .92; letter-spacing: -.012em; margin-top: 22px;
  background: linear-gradient(180deg, #ffffff 30%, #d4dbe5 100%); -webkit-background-clip: text; background-clip: text; color: transparent }}
h2 {{ font-weight: 700; font-size: 92px; letter-spacing: -.01em; margin-top: 16px; color: #e9edf3 }}
.sub {{ font-size: 44px; color: #c2cad6; margin: 26px auto 0; max-width: 1700px; line-height: 1.32 }}
.rule {{ display: flex; align-items: center; gap: 34px; margin: 66px 118px 38px; font-family: 'Plex Mono'; font-size: 30px; letter-spacing: .36em; color: #b9c4d3 }}
.rule::before, .rule::after {{ content: ""; flex: 1; height: 2px; background: #4a5768 }}
.pipe {{ display: flex; justify-content: center; align-items: flex-start; padding: 0 70px }}
.step {{ width: 360px }}
.frame {{ width: 360px; height: 280px; border-radius: 16px; overflow: hidden; border: 2px solid #4d5a6b; background: #1f2834 }}
.frame img {{ width: 100%; height: 100%; object-fit: cover; display: block }}
.frame svg {{ display: block }}
.arrow {{ width: 62px; text-align: center; font-size: 46px; color: #9aa6b6; padding-top: 108px }}
.st {{ margin-top: 22px; font-weight: 700; font-size: 33px; text-align: center }}
.st span {{ font-family: 'Plex Mono'; font-weight: 500; color: #9aa6b6; font-size: 28px; margin-right: 6px }}
.ss {{ margin-top: 6px; font-size: 26px; color: #a7b1bf; text-align: center; line-height: 1.3 }}
.stats {{ display: flex; justify-content: center; margin: 58px 70px 0 }}
.stat {{ flex: 1 1 auto; text-align: center; padding: 0 34px }}
.stat + .stat {{ border-left: 2px solid #4a5768 }}
.big {{ font-weight: 700; font-size: 80px; letter-spacing: -.02em; line-height: 1.05; white-space: nowrap }}
.big small {{ font-size: 50px; font-weight: 600; color: #a7b1bf; letter-spacing: 0 }}
.cap {{ margin-top: 18px; font-size: 27px; color: #b3bdca; line-height: 1.35 }}
.concl {{ margin: 48px auto 0; max-width: 2040px; text-align: center; font-size: 34px; line-height: 1.4; color: #dfe5ec }}
.concl b {{ color: #fff; font-weight: 700 }}
.names {{ margin-top: 40px; text-align: center; font-size: 50px; font-weight: 600 }}
.names .dot {{ color: #8b97a8; margin: 0 .35em }}
.adv {{ margin-top: 14px; text-align: center; font-size: 38px; color: #aeb8c6 }}
.foot {{ position: absolute; z-index: 3; left: 118px; right: 118px; bottom: 54px; display: flex; align-items: flex-end; gap: 34px;
  font-size: 23px; color: #8f9bab; line-height: 1.4 }}
.foot .q {{ display: flex; gap: 22px }}
.foot figure {{ text-align: center; font-family: 'Plex Mono'; font-size: 19px; color: #aeb8c6 }}
.foot figure svg {{ width: 128px; height: 128px; display: block; margin-bottom: 8px }}
.foot .txt {{ flex: 1; text-align: right }}
</style></head><body><div class="poster">
<div class="hero"></div><div class="lens"></div>
{hero_svg()}
<div class="top"><img src="{b64(os.path.join(P, 'assets/cau_logo.png'))}" alt="Central Asian University">
<div class="course"><b>Computer Vision</b><br><span>Final project</span></div></div>
<div class="main">
  <div class="kicker">COMPUTER VISION IN MEDICINE</div>
  <h1>MELANOMA</h1>
  <h2>ARTIFACT SHORTCUTS</h2>
  <p class="sub">Do synthetic artifact interventions stop dermoscopic melanoma classifiers from relying on artifacts they have never seen?</p>
  <div class="rule">FROM IMAGE TO TEST</div>
  <div class="pipe">{''.join(tiles)}</div>
  <div class="stats">{st_html}</div>
  <p class="concl"><b>Conclusion.</b> The models learn to ignore exactly the artifacts I draw, not real or unseen ones, and the trap test also flips each image's hospital archive.
  Synthetic artifacts alone do not remove the shortcut; EPVT's artifact labels help.</p>
  <p class="names">Said Tursunkulov<span class="dot">·</span>ID 230166<span class="dot">·</span>CS1-23</p>
  <p class="adv">Advisor: Prof. Ibragim Atadjanov</p>
</div>
<div class="foot">
  <div class="q"><figure>{qr(GITHUB)}code</figure><figure>{qr(DEMO)}demo</figure></div>
  <div class="txt">github.com/sourtadope/cv-artifact-robust-melanoma · 169.58.187.37:8080/melanoma<br>
  Images: ISIC 2019 (BCN20000, HAM10000, MSK), CC-BY-NC. Trap sets: Bissoto et al., ECCV-W 2022. EPVT: Yan et al., MICCAI 2023.<br>
  AI use: Claude (Anthropic) wrote most of the code and drafted the text; I chose the question and experiments and checked the results.</div>
</div>
</div></body></html>"""
    open(os.path.join(P, "poster.html"), "w").write(html)


def pdf():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": W, "height": 3179})
        pg.goto("file://" + os.path.join(P, "poster.html"))
        pg.wait_for_timeout(900)
        info = pg.evaluate("""(() => { const m = document.querySelector('.main').getBoundingClientRect();
            const f = document.querySelector('.foot').getBoundingClientRect(); return [Math.round(m.bottom), Math.round(f.top)] })()""")
        print("main ends at", info[0], "- footer starts at", info[1])
        pg.pdf(path=os.path.join(P, "poster.pdf"), width="594mm", height="841mm", print_background=True)
        pg.screenshot(path=os.path.join(P, "poster.png"))
        b.close()


if __name__ == "__main__":
    build()
    pdf()
    print("poster.pdf written")
