# Artifact-robust dermoscopic melanoma classification

Computer Vision research project (CAU, 2026–2027) — Said Tursunkulov, group CS1-23, ID 230166. Lecturer: Ibragim Atadjanov.

**Research question.** Does training with procedurally synthesised artifact counterfactuals and a prediction-consistency loss
reduce artifact shortcut reliance in melanoma classification — including for artifact types held out from synthesis —
compared with ERM and EPVT (Yan et al., MICCAI 2023) under the same backbone and data?

This is a research model, not a diagnostic tool. No clinical claims are made.

## Status (16 Dec 2026)

**Paper:** [`paper/paper.pdf`](paper/paper.pdf), generated from the result files by `paper/build_paper.py`.
**Project page:** `site/` — a static website (interactive demo, figures with table views, paper); see `site/deploy/DEPLOY.md` to put it on a server.

Findings:
- **The shortcut is real.** Trained at trap bias 1, every model reaches ≈ 0.95 validation AUC and falls close to chance on the reversed trap test (ResNet-50 ERM 0.540 ± 0.018 over three seeds, ViT-B/16 ERM ≈ 0.58).
- **My method does not fix it.** Artifact-counterfactual consistency training gives 0.555 ± 0.013 (ResNet-50, three seeds); on trap splits 2–5 it wins two and loses two; the sign of the paired difference depends on seed and split. Results are in `results/final/` and `results/overnight/`.
- **Invariance is learned, but per type.** The models ignore the synthetic artifacts they were trained with (ERM shifts p(melanoma) by +0.25 to +0.34 for an added ruler or dark corner; mine by < 0.03), but a model that never saw synthetic rulers / dark corners / hair reacts to that type as strongly as ERM.
- **The trap sets also reverse the image archive.** BCN/HAM/MSK shares and melanoma rates flip between training and test (archive alone: AUC 0.42 on the trap test), and the models follow the archive.
- **Protocol audit.** 42–49 % of trap test images share a lesion with a training image; on lesion-grouped splits (`src/make_grouped_splits.py`) both models end at chance (0.50).
- **EPVT** (authors' code, told each image's artifact domain; 13 × 5 batch, 3002 steps, 7.1 h on a T4) reaches **0.699** on the trap test, +0.116 [0.105, 0.127] over ViT-B/16 ERM with the same seed — the only method that clearly helps (one run; prompts vs. domain-balanced sampling not yet separated).

| Stage | What | Status |
|---|---|---|
| 0 | Proposal | submitted |
| 1 | Data, code, access, GPU pilot | done — label and leakage checked ([log](docs/stage1_log.md)); Derm7pt/PH2 need registration |
| 2 | ERM and EPVT baselines | ERM ResNet-50 and ViT-B/16 (3 seeds), EPVT trained |
| 3 | Artifact synthesiser + consistency training | done — λ sweep, held-out types, sensitivity test, demo predictions |
| 4 | Experiments and analysis | seeds, 5 splits, 2 backbones, lesion-grouped split, subgroups, image source, paired bootstrap |
| 5 | Report, code, demo | paper, static website, all notebooks and logs |

## Layout

```
src/prepare_isic2019.py   download ISIC 2019 and store it with the shorter side = 256 px
src/check_splits.py       label meaning, lesion leakage, artifact–label bias, coverage of the trap sets
src/data.py               datasets and transforms (same augmentation / evaluation resize as EPVT)
src/train_erm.py          training: ERM or consistency (CE(x) + CE(x') + λ·JS), ResNet-50 / ViT-B/16, CSV logs, ROC-AUC on trap and external test sets
src/epvt_setup.py         makes the released EPVT code runnable (paths only) and builds its artifact domains
src/artifacts.py          procedural artifact synthesiser: hair, ruler, ink, dark corner, gel bubble, colour patch (+ occlusion ablation)
src/make_gallery.py       visual check of the synthesiser on real ISIC images
src/make_grouped_splits.py lesion-grouped trap splits (removes the lesion leakage found in Stage 1)
scripts/fetch_external.sh clones the external repositories at pinned commits
src/analysis.py           seed summary, paired bootstrap, subgroups, artifact sensitivity, demo predictions
notebooks/                Kaggle notebooks 01–11 (data, pilot, first results, λ sweep, seeds + analysis, grouped splits, ViT + EPVT,
                          held-out types + splits, image source, grouped/ViT seeds, EPVT evaluation)
src/epvt_eval.py          evaluates a trained EPVT checkpoint on the trap parts (same files as train_erm.py)
paper/                    paper sources, figures, build_paper.py → paper.pdf
site/                     project page (index.html) and build_data.py; live copy: http://169.58.187.37:8080/melanoma/
results/                  CSV/JSON results that the report uses
docs/                     stage logs (decisions, findings, deviations from the proposal)
```

## Setup

Python 3.10+ and one GPU with ≥ 16 GB (all runs used a free Kaggle T4). CPU works for code tests only.

```bash
git clone https://github.com/sourtadope/cv-artifact-robust-melanoma && cd cv-artifact-robust-melanoma
pip install -r requirements.txt
bash scripts/fetch_external.sh external          # trap sets, artifact labels, EPVT code (pinned commits)
python src/prepare_isic2019.py --download --out data/isic2019_256   # ISIC 2019, shorter side 256 px (~9 GB download)
```

## Data sources

- **ISIC 2019 training set** (25,331 images: BCN20000, HAM10000, MSK), official archive https://challenge.isic-archive.com/data, CC-BY-NC. `prepare_isic2019.py` downloads it.
- **Trap sets and inferred artifact labels** of Bissoto et al. (ECCV-W 2022), https://github.com/alceubissoto/artifact-generalization-skin @54b20fb. 6 bias levels × 10 splits of the 20,599 non-carcinoma images. Trap split 1 at bias 1 (main comparison): 12,359 train / 2,059 validation / 6,181 test images, 18 % melanoma.
- **EPVT code** of Yan et al. (MICCAI 2023), https://github.com/SiyuanYan1/EPVT @8d46593.

## Key settings

| Setting | Value |
|---|---|
| Backbones | ResNet-50 (torchvision IMAGENET1K_V2), ViT-B/16 (IMAGENET1K_V1), 2-class head |
| Optimiser | AdamW, one-cycle cosine schedule, weight decay 1e-4; backbone lr 1e-4 (ResNet) / 2e-5 (ViT), head lr ×10 |
| Training | 8 epochs, batch 64, mixed precision; checkpoint with the best validation ROC-AUC |
| Input | random flips, resized crop (scale 0.75–1) to 224 px, rotation ±45°, hue jitter 0.1 (train); resize 224 × 224 (test) — same as EPVT |
| My method | each image x paired with x′ = same augmented view + 1–2 synthetic artifacts outside the Otsu lesion mask; loss CE(x) + CE(x′) + λ·JS, λ = 1 |
| Artifact types | hair, ruler, ink, dark corner, gel bubble, colour patch (`--types`; `occlusion` = grey-box control) |
| EPVT | authors' code, 13 images × 5 artifact domains per step, 3,002 steps (published 26 × 5 does not fit a T4) |
| Evaluation | ROC-AUC on the trap test part; paired bootstrap (1,000 resamples) vs ERM with the same seed |

## Reproduce the main results

Main comparison (Table "ERM vs my method", trap split 1, bias 1, seeds 0–2, ResNet-50):

```bash
R="--data data/isic2019_256 --splits external/artifact-generalization-skin/trap_sets --backbone resnet50 --split 1 --bias 1 --epochs 8 --batch 64 --eval_test --out results/main"
for seed in 0 1 2; do
  python src/train_erm.py $R --seed $seed --method erm                      # baseline (ERM)
  python src/train_erm.py $R --seed $seed --method consistency --lam 1      # my method
done
python src/analysis.py summary --runs "results/main/**/metrics.json" \
    --inferred external/artifact-generalization-skin/isic_inferred_wocarcinoma.csv --out results/main/summary   # seeds, paired bootstrap, subgroups
```

ResNet-50 training is deterministic for a fixed seed (a re-run reproduced the AUC exactly). Each ERM run takes ≈ 8 min and each consistency run ≈ 20 min on a T4.

Every number in the paper comes from one of these Kaggle notebooks (they clone this repository and need the output of notebook 01 as input):

| Notebook | Kaggle run | What it produces |
|---|---|---|
| 01 / 02 | notebook-1a, notebook-1b | data at 256 px, label and leakage checks, GPU timing |
| 03 / 04 | melanoma-first-results, melanoma-lambda-sweep | first ERM vs method runs, λ ∈ {0, 1, 5, 10} |
| 05 | melanoma-seeds-analysis | **main comparison** (seeds 0–2), subgroups, sensitivity test, demo predictions |
| 06 / 10 | melanoma-grouped-epvt, melanoma-grouped-vit-seeds | lesion-grouped splits; ViT seeds 1–2 |
| 07 / 11 | melanoma-vit-epvt, melanoma-epvt-eval | ViT-B/16 ERM and method, EPVT training and trap-test evaluation |
| 08 / 09 | melanoma-heldout-splits, melanoma-source-cpu | held-out artifact types, trap splits 2–5, image-source analysis |
| 12 / 13 | melanoma-occlusion-balanced, melanoma-lam0-balanced | controls: grey occlusion, λ = 0 (3 seeds), EPVT-style balanced sampling |

`paper/build_paper.py` builds `paper/paper.pdf` from the result files in `results/`; `site/build_data.py` builds the data of the project page.

## Rules this project follows

- The main comparison uses the published trap splits (for comparability with prior work); because they leak lesions between parts, the main comparison is repeated on a lesion-grouped split where no `lesion_id` appears in two parts.
- Hyperparameters and checkpoints are chosen on the in-distribution validation set only; trap test sets and external datasets are test-only.
- Baselines and the method share backbone, data, augmentation and number of epochs.
- Every result is reported as it comes out, also when the hypothesis is not supported.

## External resources

| Resource | Use | Licence / terms |
|---|---|---|
| ISIC 2019 training set (BCN20000, HAM10000, MSK) — challenge.isic-archive.com | training and in-distribution test | CC-BY-NC |
| Trap sets + inferred artifact labels — github.com/alceubissoto/artifact-generalization-skin @54b20fb | splits and analysis | no licence file; fetched, not copied; cited |
| Manual artifact annotations — github.com/alceubissoto/debiasing-skin @f93c865 | validation of the synthesiser | no licence file; fetched, not copied; cited |
| EPVT code — github.com/SiyuanYan1/EPVT @8d46593 | baseline | no licence file; fetched, not copied; cited |
| Derm7pt (EDRA atlas), PH2, PAD-UFES-20 | planned external test; not used (registration needed) | download agreements / CC BY 4.0 |
| torchvision ImageNet weights (ResNet-50 V2, ViT-B/16 V1) | backbones | BSD-3-Clause |

## Use of AI assistance

I used Claude (Anthropic), an AI assistant, extensively in this project: it wrote most of the code, prepared and launched the Kaggle notebooks through my browser, ran the analyses and drafted the paper, poster and project page. I chose the topic and research question, decided on the experiments, reviewed the code, results and text, and take responsibility for them.
