"""Builds notebooks 07 (ViT-B/16 + full EPVT + grouped seeds) and 08 (held-out artifact types + more trap splits + source analysis)."""
import json

SETUP = "".join(json.load(open("notebooks/03_first_results_kaggle.ipynb"))["cells"][1]["source"])


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def save(cells, path):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(path, "w"), indent=1)


SUMMARY = '''!python src/analysis.py summary --runs "results/**/metrics.json" --inferred external/artifact-generalization-skin/isic_inferred_wocarcinoma.csv --out {OUT}
import pandas as pd
print(pd.read_csv("{OUT}/seed_summary.csv").round(4).to_string(index=False))
print(pd.read_csv("{OUT}/paired_bootstrap.csv").round(4).to_string(index=False))'''

C = [
    md("""# Stage 4b — ViT-B/16, full EPVT, lesion-grouped seeds (Kaggle, GPU)

**Input:** output of `notebook-1a` (ISIC 2019 at 256 px).

1. ViT-B/16 (the backbone of EPVT): ERM and my consistency training (λ = 1), trap split 1, bias 1, seeds 0–2.
2. EPVT, released code with path fixes only: 13 images × 5 artifact domains per step (the published 26 do not fit a T4),
   3002 steps = the same number of training images as the published 1501 steps × 26. Evaluated on the trap test with `src/epvt_eval.py`.
3. ResNet-50 ERM and consistency on the lesion-grouped bias-1 split, seeds 1 and 2 (seed 0 is in `melanoma-grouped-epvt`)."""),
    code(SETUP),
    code('''!pip -q install wilds 2>/dev/null
VIT = f"--data {DATA} --splits {SPLITS} --backbone vit_b_16 --split 1 --epochs 8 --batch 64 --workers 4 --eval_test --out results/vit"
!python src/train_erm.py {VIT} --bias 1 --seed 0 --method erm
!python src/train_erm.py {VIT} --bias 1 --seed 0 --method consistency --lam 1'''),
    code('''import time
!python src/epvt_setup.py --epvt external/EPVT --images {DATA}/images --splits {SPLITS} --work /kaggle/working/epvt --bias 1 --split 1
t = time.time()
r = subprocess.run("""cd /kaggle/working/epvt && WANDB_MODE=disabled python -m domainbed.scripts.train_epvt --data_dir ./domainbed/data/ \\
  --steps 3002 --dataset SKIN --test_env 0 --algorithm DoPrompt_group_decompose --output_dir results/full \\
  --hparams '{"lr": 5e-6, "lr_classifier": 5e-5, "batch_size": 13, "wd_classifier": 1e-5, "prompt_dim": 10}' --exp epvt_full 2>&1 \\
  | grep -v -i "warn" | grep -i -E "epoch|roc|auc|val|stop|error|Traceback|size" | tail -120""", shell=True, capture_output=True, text=True)
print(r.stdout[-8000:])
print(f"EPVT 3002 steps (13 x 5): {(time.time()-t)/60:.1f} min")
!ls -la /kaggle/working/epvt/results/full
!python src/epvt_eval.py --epvt /kaggle/working/epvt --ckpt /kaggle/working/epvt/results/full/epvt_full.pkl --images /kaggle/working/epvt/isic_images_plain --splits {SPLITS} --bias 1 --split 1 --steps 3002 --out results/epvt'''),
    code('''!python src/make_grouped_splits.py --isic {DATA} --splits {SPLITS} --out /kaggle/working/grouped/artifact-generalization-skin/trap_sets
GSPLITS = "/kaggle/working/grouped/artifact-generalization-skin/trap_sets"
G = f"--data {DATA} --splits {GSPLITS} --backbone resnet50 --split 1 --epochs 8 --batch 64 --workers 4 --eval_test --out results/grouped"
for seed in [1, 2]:
    !python src/train_erm.py {G} --bias 1 --seed {seed} --method erm
    !python src/train_erm.py {G} --bias 1 --seed {seed} --method consistency --lam 1'''),
    code('''for seed in [1, 2]:
    !python src/train_erm.py {VIT} --bias 1 --seed {seed} --method erm
    !python src/train_erm.py {VIT} --bias 1 --seed {seed} --method consistency --lam 1'''),
    code(SUMMARY.replace("{OUT}", "results/summary_c")),
    code('!find results -name "best.pt" -delete; rm -rf /kaggle/working/repo/external /kaggle/working/epvt/domainbed/data /kaggle/working/epvt/isic_images_plain; ls -R results | head -60'),
]
save(C, "notebooks/07_vit_epvt_grouped_kaggle.ipynb")

TYPES = ["hair", "ruler", "ink", "dark_corner", "gel_bubble", "patch"]
D = [
    md("""# Stage 4c — held-out artifact types and more trap splits (Kaggle, GPU)

**Input:** output of `notebook-1a`.

1. Held-out types (trap split 1, bias 1, seed 0): consistency training without rulers, without dark corners, without hair,
   plus ERM and the full method again (as references and a reproducibility check). Sensitivity test for all five models:
   does invariance reach the artifact type that was never synthesised in training?
2. Trap splits 2–4 at bias 1, seed 0: ERM vs consistency (λ = 1). (The image-source analysis runs on CPU in `melanoma-source-cpu`.)"""),
    code(SETUP),
    code(f'''R = f"--data {{DATA}} --splits {{SPLITS}} --backbone resnet50 --epochs 8 --batch 64 --workers 4 --eval_test --out results/more"
TYPES = {TYPES}
!python src/train_erm.py {{R}} --split 1 --bias 1 --seed 0 --method erm
!python src/train_erm.py {{R}} --split 1 --bias 1 --seed 0 --method consistency --lam 1
for held in ["ruler", "dark_corner", "hair"]:
    types = ",".join(t for t in TYPES if t != held)
    !python src/train_erm.py {{R}} --split 1 --bias 1 --seed 0 --method consistency --lam 1 --types {{types}}'''),
    code('''M = "results/more"
S = "resnet50_bias1_split1_seed0"
!python src/analysis.py sensitivity --data {DATA} --splits {SPLITS} --bias 1 --n 500 --ckpt ERM={M}/erm_{S} --ckpt all_types={M}/cons_lam1_{S} --ckpt without_ruler={M}/cons_lam1_without_ruler_{S} --ckpt without_dark_corner={M}/cons_lam1_without_dark_corner_{S} --ckpt without_hair={M}/cons_lam1_without_hair_{S} --out results/heldout'''),
    code('''for split in [2, 3, 4]:
    !python src/train_erm.py {R} --split {split} --bias 1 --seed 0 --method erm
    !python src/train_erm.py {R} --split {split} --bias 1 --seed 0 --method consistency --lam 1'''),
    code(SUMMARY.replace("{OUT}", "results/summary_d")),
    code('!find results -name "best.pt" -delete; rm -rf /kaggle/working/repo/external; ls -R results | head -60'),
]
save(D, "notebooks/08_heldout_splits_source_kaggle.ipynb")
print("ok")

E = [
    md("""# Image-source analysis on CPU (inputs: notebook-1a, melanoma-first-results, melanoma-seeds-analysis)

Which archive each ISIC 2019 image comes from (BCN20000, HAM10000, MSK), how the sources are distributed over the parts of trap split 1 at bias 1,
and how well the already trained models rank melanomas inside each source (their saved test predictions)."""),
    code(SETUP.replace('!nvidia-smi --query-gpu=name,memory.total --format=csv', '')),
    code('''!python src/analysis.py source --data {DATA} --splits {SPLITS} --bias 1 --inferred external/artifact-generalization-skin/isic_inferred_wocarcinoma.csv --runs "/kaggle/input/**/metrics.json" --out results/source
import pandas as pd
print(pd.read_csv("results/source/source_parts.csv").round(3).to_string(index=False))
print(pd.read_csv("results/source/source_auc.csv").round(3).to_string(index=False))'''),
    code('!rm -rf /kaggle/working/repo/external'),
]
save(E, "notebooks/09_source_cpu_kaggle.ipynb")

F = [
    md("""# Stage 4d — lesion-grouped seeds 1–2 and ViT-B/16 seeds 1–2 (Kaggle, GPU)

**Input:** output of `notebook-1a`. Same runs as the last two cells of `melanoma-vit-epvt`, started in parallel because the EPVT run there takes most of the night.
Training is deterministic for a fixed seed, so if both notebooks finish they give identical numbers."""),
    code(SETUP),
    C[4],
    code('''VIT = f"--data {DATA} --splits {SPLITS} --backbone vit_b_16 --split 1 --epochs 8 --batch 64 --workers 4 --eval_test --out results/vit"
for seed in [1, 2]:
    !python src/train_erm.py {VIT} --bias 1 --seed {seed} --method erm
    !python src/train_erm.py {VIT} --bias 1 --seed {seed} --method consistency --lam 1'''),
    code(SUMMARY.replace("{OUT}", "results/summary_f")),
    code('!find results -name "best.pt" -delete; rm -rf /kaggle/working/repo/external; ls -R results | head -40'),
]
save(F, "notebooks/10_grouped_vit_seeds_kaggle.ipynb")


G = [
    md("""# EPVT evaluation on the trap test (input: output of `melanoma-vit-epvt`, which holds the trained EPVT checkpoint)

The EPVT run in `melanoma-vit-epvt` trained for 3002 steps (423.6 min) but its evaluation stopped on a bookkeeping bug of the released code
(the checkpoint records 4 domains, the prompts were trained for 5). `src/epvt_eval.py` now reads the number of domains from the saved prompts."""),
    code(SETUP),
    code('''!pip -q install wilds 2>/dev/null
!python src/epvt_setup.py --epvt external/EPVT --images {DATA}/images --splits {SPLITS} --work /kaggle/working/epvt --bias 1 --split 1
CK = sorted(glob.glob("/kaggle/input/**/epvt_full.pkl", recursive=True))
print(CK)
!python src/epvt_eval.py --epvt /kaggle/working/epvt --ckpt {CK[0]} --images /kaggle/working/epvt/isic_images_plain --splits {SPLITS} --bias 1 --split 1 --steps 3002 --out results/epvt'''),
    code('''import json, pandas as pd
from sklearn.metrics import roc_auc_score
m = json.load(open(glob.glob("results/epvt/*/metrics.json")[0])); print(m)
p = pd.read_csv(glob.glob("results/epvt/*/pred_test.csv")[0])
E = sorted(glob.glob("/kaggle/input/**/erm_vit_b_16_bias1_split1_seed0/pred_test.csv", recursive=True))
if E:
    import numpy as np
    a = pd.read_csv(E[0]).merge(p, on="image", suffixes=("_erm", "_epvt"))
    rng = np.random.default_rng(0); d = []
    for _ in range(1000):
        s = rng.choice(len(a), len(a))
        d.append(roc_auc_score(a.y_erm.values[s], a.p_epvt.values[s]) - roc_auc_score(a.y_erm.values[s], a.p_erm.values[s]))
    print("EPVT_VS_VIT_ERM", round(float(np.mean(d)), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4))'''),
    code('!rm -rf /kaggle/working/repo/external /kaggle/working/epvt/domainbed/data /kaggle/working/epvt/isic_images_plain'),
]
save(G, "notebooks/11_epvt_eval_kaggle.ipynb")
