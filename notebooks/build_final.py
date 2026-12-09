"""Builds notebooks 05 (seeds + analysis + demo) and 06 (lesion-grouped splits + EPVT)."""
import json

SETUP = open("notebooks/03_first_results_kaggle.ipynb").read()
SETUP = "".join(json.loads(SETUP)["cells"][1]["source"])


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def save(cells, path):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(path, "w"), indent=1)


A = [
    md("""# Stage 4 — seeds, paired bootstrap, per-artifact subgroups, sensitivity, demo (Kaggle, GPU)

**Inputs:** outputs of `notebook-1a` (data), `melanoma-first-results` and `melanoma-lambda-sweep` (earlier runs, analysed together with the new ones).

1. ERM and consistency training (λ = 1, fixed in advance) on trap bias 1, **seeds 1 and 2** (seed 0 is in `melanoma-first-results`).
2. Sensitivity: add each synthetic artifact type to clean trap-test images and measure how p(melanoma) moves, for ERM and for my method.
3. Demo: predictions of both models on the gallery tiles (for the website).
4. Summary over all runs: mean ± std over seeds, paired bootstrap of the AUC difference vs ERM, AUC per artifact subgroup."""),
    code(SETUP),
    code('''COMMON = f"--data {DATA} --splits {SPLITS} --backbone resnet50 --split 1 --epochs 8 --batch 64 --workers 4 --eval_test --out results/final"
for seed in [1, 2]:
    !python src/train_erm.py {COMMON} --bias 1 --seed {seed} --method erm
    !python src/train_erm.py {COMMON} --bias 1 --seed {seed} --method consistency --lam 1'''),
    code('''E, C = "results/final/erm_resnet50_bias1_split1_seed1", "results/final/cons_lam1_resnet50_bias1_split1_seed1"
!python src/analysis.py sensitivity --data {DATA} --splits {SPLITS} --bias 1 --n 500 --ckpt ERM={E} --ckpt Consistency={C} --out results/final
!python src/make_gallery.py --data {DATA} --splits {SPLITS} --n 8 --out results/stage3
!python src/analysis.py demo --data {DATA} --splits {SPLITS} --gallery_csv results/stage3/artifact_gallery_images.csv --ckpt ERM={E} --ckpt Consistency={C} --out results/final'''),
    code('''!python src/analysis.py summary --runs "/kaggle/**/metrics.json" --inferred external/artifact-generalization-skin/isic_inferred_wocarcinoma.csv --out results/final
import pandas as pd
print(pd.read_csv("results/final/seed_summary.csv").round(4).to_string(index=False))
print(pd.read_csv("results/final/paired_bootstrap.csv").round(4).to_string(index=False))'''),
    code('!find results -name "best.pt" -delete; rm -rf /kaggle/working/repo/external; ls -R results | head -40'),
]
save(A, "notebooks/05_seeds_analysis_kaggle.ipynb")

B = [
    md("""# Stage 4 — lesion-grouped trap splits + EPVT (Kaggle, GPU)

**Input:** output of `notebook-1a`.

1. Build lesion-grouped versions of all trap splits (no lesion in two parts) and check them.
2. ERM vs consistency training (λ = 1) on the grouped bias-1 split, seed 0.
3. EPVT (released code, paths only) with 13 images per domain, 51 steps: does it run on a T4?"""),
    code(SETUP),
    code('''!python src/make_grouped_splits.py --isic {DATA} --splits {SPLITS} --out /kaggle/working/grouped/artifact-generalization-skin/trap_sets
!cp external/artifact-generalization-skin/isic_inferred_wocarcinoma.csv /kaggle/working/grouped/artifact-generalization-skin/
!python src/check_splits.py --isic {DATA} --external /kaggle/working/grouped --out results/grouped_checks
GSPLITS = "/kaggle/working/grouped/artifact-generalization-skin/trap_sets"'''),
    code('''COMMON = f"--data {DATA} --splits {GSPLITS} --backbone resnet50 --split 1 --seed 0 --epochs 8 --batch 64 --workers 4 --eval_test --out results/grouped"
!python src/train_erm.py {COMMON} --bias 1 --method erm
!python src/train_erm.py {COMMON} --bias 1 --method consistency --lam 1'''),
    code('''!pip -q install wilds 2>/dev/null
!python src/epvt_setup.py --epvt external/EPVT --images {DATA}/images --splits {SPLITS} --work /kaggle/working/epvt --bias 0 --split 1
import time
t = time.time()
r = subprocess.run("""cd /kaggle/working/epvt && WANDB_MODE=disabled python -m domainbed.scripts.train_epvt --data_dir ./domainbed/data/ \\
  --steps 51 --dataset SKIN --test_env 0 --algorithm DoPrompt_group_decompose --output_dir results/pilot \\
  --hparams '{"lr": 5e-6, "lr_classifier": 5e-5, "batch_size": 13, "wd_classifier": 1e-5, "prompt_dim": 10}' --exp epvt_pilot""",
  shell=True, capture_output=True, text=True)
print(r.stdout[-3000:]); print(r.stderr[-2500:] if r.returncode else "")
print(f"EPVT 51 steps (13 x 5): {(time.time()-t)/60:.1f} min, exit code {r.returncode}")'''),
    code('!find results -name "best.pt" -delete; rm -rf /kaggle/working/repo/external /kaggle/working/epvt/domainbed/data /kaggle/working/epvt/isic_images_plain; ls -R results | head -30'),
]
save(B, "notebooks/06_grouped_epvt_kaggle.ipynb")
print("ok")
