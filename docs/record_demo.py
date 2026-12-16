import os, subprocess, time, glob
from playwright.sync_api import sync_playwright
SITE = "/home/claude/cv-artifact-robust-melanoma/site"
srv = subprocess.Popen(["python3", "-m", "http.server", "8765", "--bind", "127.0.0.1"], cwd=SITE,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
CAP = """(()=>{let d=document.getElementById('vcap'); if(!d){d=document.createElement('div'); d.id='vcap';
d.style.cssText='position:fixed;left:50%;bottom:28px;transform:translateX(-50%);max-width:1100px;background:rgba(20,40,75,.94);color:#fff;font:500 21px/1.4 "Plex Sans",system-ui,sans-serif;padding:14px 22px;border-radius:8px;z-index:9999;box-shadow:0 4px 18px rgba(0,0,0,.25);transition:opacity .3s';
document.body.appendChild(d);} d.innerHTML=TEXT; d.style.opacity=TEXT?1:0;})()"""
def cap(pg, t):
    pg.evaluate(CAP.replace("TEXT", repr(t)))
try:
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 1440, "height": 900}, record_video_dir="raw", record_video_size={"width": 1440, "height": 900})
        pg = ctx.new_page()
        pg.goto("http://127.0.0.1:8765/index.html"); pg.wait_for_timeout(1200)
        cap(pg, "Artifact-robust melanoma classification — demo. Said Tursunkulov (230166, CS1-23), Computer Vision final project.")
        pg.wait_for_timeout(3500)
        cap(pg, "")
        pg.evaluate("window.scrollTo({top: document.getElementById('demo').getBoundingClientRect().top + window.scrollY - 40, behavior: 'smooth'})"); pg.wait_for_timeout(1600)
        cap(pg, "Two ResNet-50 classifiers trained on the trap set (bias 1), where rulers and dark corners mostly appear on melanomas. Every probability was computed for exactly these pixels.")
        pg.wait_for_timeout(5500)
        pg.click("#thumbs button[data-row='2']"); pg.wait_for_timeout(1200)
        cap(pg, "Image 3 is a melanoma. Both models are confident: standard training (ERM) 0.96, mine 0.99.")
        pg.wait_for_timeout(4000)
        pg.click("#chips button[data-v='hair']"); pg.wait_for_timeout(800)
        cap(pg, "Add synthetic hair outside the lesion: ERM drops to 0.06 and now calls it benign. My model stays at 0.97.")
        sl = pg.locator("#split"); box = sl.bounding_box()
        for x in [0.5, 0.35, 0.2, 0.1, 0.25, 0.5, 0.7, 0.9, 0.7, 0.5]:
            sl.evaluate(f"(e)=>{{e.value={int(x*100)}; e.dispatchEvent(new Event('input',{{bubbles:true}}))}}"); pg.wait_for_timeout(330)
        pg.wait_for_timeout(3000)
        pg.click("#chips button[data-v='dark_corner']"); pg.wait_for_timeout(800)
        cap(pg, "A dark lens corner: ERM 0.998, mine 0.97 — my model ignores the drawn artifacts it was trained with.")
        pg.wait_for_timeout(4000)
        pg.click("#thumbs button[data-row='1']"); pg.wait_for_timeout(400)
        pg.click("#chips button[data-v='original']"); pg.wait_for_timeout(800)
        cap(pg, "Failure case: image 2 is also a melanoma, but both models miss it (ERM 0.04, mine 0.003).")
        pg.wait_for_timeout(4000)
        pg.click("#chips button[data-v='ruler']"); pg.wait_for_timeout(800)
        cap(pg, "Add a ruler: ERM jumps to 0.79 — right for the wrong reason, the ruler. My model ignores the ruler and still misses the melanoma.")
        pg.wait_for_timeout(6000)
        cap(pg, "")
        pg.evaluate("document.getElementById('resChart').scrollIntoView({block:'center',behavior:'smooth'})"); pg.wait_for_timeout(1500)
        cap(pg, "On the trap test (artifacts reversed) every model is close to chance, 0.50–0.59. Only EPVT, which is told each image's artifacts, reaches 0.70.")
        pg.wait_for_timeout(5000)
        pg.click("button[data-metric='val']"); pg.wait_for_timeout(600)
        cap(pg, "On validation, which has the training bias, the same models look excellent: about 0.95. The shortcut hides there.")
        pg.wait_for_timeout(5000)
        pg.click("button[data-metric='test']"); pg.wait_for_timeout(600)
        cap(pg, "")
        pg.evaluate("document.getElementById('sensChart').scrollIntoView({block:'center',behavior:'smooth'})"); pg.wait_for_timeout(1500)
        cap(pg, "Drawing one artifact on clean test images: ERM's probability moves by up to ±0.3; my model hardly moves.")
        pg.wait_for_timeout(5000)
        pg.click("#sensControls button[data-set='heldout']"); pg.wait_for_timeout(800)
        cap(pg, "But a model that never saw synthetic rulers still reacts to rulers like ERM: the invariance is learned one artifact type at a time.")
        pg.wait_for_timeout(6500)
        cap(pg, "Code, paper and all results: github.com/sourtadope/cv-artifact-robust-melanoma")
        pg.wait_for_timeout(3500)
        ctx.close(); b.close()
finally:
    srv.terminate()
v = sorted(glob.glob("raw/*.webm"), key=os.path.getmtime)[-1]
print(v)
