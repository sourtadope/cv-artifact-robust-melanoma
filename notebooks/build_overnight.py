"""Builds notebooks/03_first_results_kaggle.ipynb (run: python notebooks/build_overnight.py)."""
import json


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


SETUP = '''REPO = "https://github.com/sourtadope/cv-artifact-robust-melanoma.git"
import os, subprocess, glob
os.chdir("/kaggle/working")
if not os.path.exists("repo"):
    subprocess.run(["git", "clone", "-q", REPO, "repo"], check=True)
os.chdir("/kaggle/working/repo")
subprocess.run(["git", "pull", "-q"], check=True)
subprocess.run(["bash", "scripts/fetch_external.sh", "external"], check=True)
print(subprocess.run(["git", "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout)
cands = glob.glob("/kaggle/input/**/images", recursive=True)
DATA = os.path.dirname(sorted(cands, key=len)[0])
SPLITS = "external/artifact-generalization-skin/trap_sets"
print("ISIC data:", DATA, "-", len(os.listdir(DATA + "/images")), "images")
!nvidia-smi --query-gpu=name,memory.total --format=csv'''

cells = [
    md("""# Stage 2–3 — first results (Kaggle, GPU)

**Kaggle settings:** Accelerator **GPU T4 x2** · Internet **On** · *Add Input* → output of notebook 1a (ISIC 2019, 256 px).

1. Artifact gallery: real ISIC images with each synthetic artifact type (visual check of the synthesiser).
2. ResNet-50, trap set **bias 1** (strongest artifact–label correlation; reversed in test) and **bias 0**, split 1, seed 0, 8 epochs:
   ERM vs. artifact-counterfactual consistency training (λ = 1, all six types).
3. EPVT (released code, paths only) — 51 steps, to show that the baseline runs and to time it.
4. ViT-B/16 ERM, 1 epoch — timing for the matched comparison.

These are **first single-seed results**, not the final comparison (that needs several seeds and all bias levels)."""),
    code(SETUP),
    md("## 0. Split checks again (fixed: ~2k ISIC 2019 MSK images are named '<id>_downsampled')"),
    code('!python src/check_splits.py --isic {DATA} --external external --out results/stage1'),
    md("## 1. Artifact gallery"),
    code('!python src/make_gallery.py --data {DATA} --splits {SPLITS} --n 8 --out results/stage3\n'
         'from IPython.display import Image as IPImage, display\n'
         'display(IPImage("results/stage3/artifact_gallery.jpg", width=1400))'),
    md("## 2. ResNet-50: ERM vs. consistency training (bias 1, then bias 0)"),
    code('''COMMON = f"--data {DATA} --splits {SPLITS} --backbone resnet50 --split 1 --seed 0 --epochs 8 --batch 64 --workers 4 --eval_test --out results/stage2"
for bias in [1, 0]:
    !python src/train_erm.py {COMMON} --bias {bias} --method erm
    !python src/train_erm.py {COMMON} --bias {bias} --method consistency --lam 1.0'''),
    md("## 3. EPVT — released code, 51 steps (timing and smoke test)"),
    code('''!pip -q install wilds 2>/dev/null
!python src/epvt_setup.py --epvt external/EPVT --images {DATA}/images --splits {SPLITS} --work /kaggle/working/epvt --bias 0 --split 1
import time
t = time.time()
r = subprocess.run("""cd /kaggle/working/epvt && WANDB_MODE=disabled python -m domainbed.scripts.train_epvt --data_dir ./domainbed/data/ \\
  --steps 51 --dataset SKIN --test_env 0 --algorithm DoPrompt_group_decompose --output_dir results/pilot \\
  --hparams '{"lr": 5e-6, "lr_classifier": 5e-5, "batch_size": 26, "wd_classifier": 1e-5, "prompt_dim": 10}' --exp epvt_pilot""",
  shell=True, capture_output=True, text=True)
epvt_sec = time.time() - t
print(r.stdout[-2500:]); print(r.stderr[-2500:] if r.returncode else "")
print(f"EPVT 51 steps: {epvt_sec/60:.1f} min, exit code {r.returncode}")
os.makedirs("results/stage2", exist_ok=True)
open("results/stage2/epvt_pilot.txt", "w").write(f"exit={r.returncode} minutes={epvt_sec/60:.2f}\\n" + r.stdout[-5000:] + "\\n" + r.stderr[-3000:])'''),
    md("## 4. ViT-B/16 ERM, 1 epoch (timing)"),
    code('!python src/train_erm.py --data {DATA} --splits {SPLITS} --backbone vit_b_16 --bias 0 --split 1 --seed 0 --epochs 1 --batch 64 --workers 4 --out results/stage1_timing'),
    md("## 5. Summary"),
    code('''import pandas as pd, json
pd.set_option("display.width", 200)
R = pd.read_csv("results/stage2/runs.csv")
cols = ["method", "bias", "best_val_auc", "test_auc", "test_bacc", "n", "pos"]
R = R.rename(columns={"test_n": "n", "test_pos": "pos"})
S = R[[c for c in cols if c in R.columns]].sort_values(["bias", "method"])
S.to_csv("results/stage2/first_results.csv", index=False)
print(S.round(4).to_string(index=False))
rows = []
for f in sorted(glob.glob("results/*/*/epochs.csv")):
    e = pd.read_csv(f); c = json.load(open(os.path.dirname(f) + "/config.json"))
    rows.append(dict(run=os.path.basename(os.path.dirname(f)), gpu=c["gpu"], sec_per_epoch=e.sec_train.mean(),
                     img_per_sec=e.img_per_sec.mean(), max_mem_gb=e.max_mem_gb.max()))
T = pd.DataFrame(rows); T.to_csv("results/stage2/timing.csv", index=False); print(T.round(1).to_string(index=False))'''),
    code('!rm -rf /kaggle/working/repo/external /kaggle/working/epvt/domainbed/data\n!find results -name "best.pt" -delete; ls -R results | head -60'),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/03_first_results_kaggle.ipynb", "w"), indent=1)
print("ok")
