# 5 Results

## 5.1 The shortcut is reproduced

Trained on the unbiased split (bias 0), ERM reaches a validation AUC of 0.914 and a test AUC of 0.906. Trained at bias 1, it looks even better on validation (0.949) but falls to **0.561** on the test part, where the artifact–label correlation is reversed — close to chance. Validation performance under the training bias says nothing about robustness, which is the failure this project targets.

## 5.2 Artifact-counterfactual training vs ERM

Table 1 gives the trap-test AUC at bias 1 over 3 seeds (0, 1, 2), the main comparison of this report.

| Method (ResNet-50, bias 1) | seeds | Validation AUC | Trap-test AUC, mean ± std |
|---|---|---|---|
| ERM | 3 | 0.948 | **0.540 ± 0.018** |
| Consistency, λ = 1 (mine) | 3 | 0.951 | **0.555 ± 0.013** |

: Main comparison on trap split 1 at bias 1.

![Left: validation (open) and trap-test (filled) AUC of each seed at bias 1; bars are the means. Right: trap-test AUC of the λ sweep (seed 0).](fig_results.png){width=92%}

Paired bootstrap of the AUC difference (mine − ERM, same seed and test images): seed 0: -0.021 [95 % CI -0.029, -0.012]; seed 1: +0.033 [95 % CI +0.024, +0.042]; seed 2: +0.031 [95 % CI +0.022, +0.040].

The mean difference is +0.014. Every interval excludes zero, but the sign differs: my method is better for 2 seed(s) and worse for 1. The bootstrap covers only the sampling of test images; the training seed changes the result more than the method does, so I cannot claim a difference in either direction.

**λ sweep (seed 0, bias 1).** Validation and trap-test AUC for the strength of the consistency term (λ = 0 is ablation a: synthetic artifacts as augmentation only):

| Method | λ | Validation AUC | Trap-test AUC |
|---|---|---|---|
| ERM | – | 0.949 | 0.561 |
| Consistency | 0 | 0.950 | 0.535 |
| Consistency | 1 | 0.954 | 0.541 |
| Consistency | 5 | 0.951 | 0.543 |
| Consistency | 10 | 0.955 | 0.538 |

: λ sweep, ResNet-50, trap split 1, bias 1, seed 0.

All variants with synthetic artifacts end between 0.535 and 0.543, below ERM (0.561); the size of λ hardly matters, and λ = 0 is not better than λ > 0. On validation every variant is slightly *above* ERM, so the validation-based protocol would select them.

## 5.3 Other trap splits

Seed 0 on trap splits 2–5 at bias 1 (split 1 re-run in the same notebook for reference). Paired bootstrap as above:

| Split | ERM | Mine (λ = 1) | Mine − ERM [95 % CI] |
|---|---|---|---|
| 1 | 0.561 | 0.540 | -0.021 [-0.029, -0.012] |
| 2 | 0.534 | 0.522 | -0.012 [-0.020, -0.004] |
| 3 | 0.516 | 0.546 | +0.030 [+0.021, +0.038] |
| 4 | 0.504 | 0.519 | +0.015 [+0.007, +0.023] |
| 5 | 0.531 | 0.508 | -0.023 [-0.032, -0.014] |

: ResNet-50 on further trap splits, bias 1, seed 0.

SPLITS_TEXT
## 5.4 ViT-B/16 and EPVT

EPVT is built on ViT-B/16, so I repeated ERM and my method with that backbone (same recipe, learning rate 2·10⁻⁵) and ran EPVT from its released code (Section 4). Trap split 1, bias 1:

| Method (ViT-B/16) | runs | Validation AUC | Trap-test AUC |
|---|---|---|---|
| ERM | 3 | 0.953 ± 0.000 | **0.571 ± 0.014** |
| Consistency, λ = 1 (mine) | 3 | 0.954 ± 0.001 | **0.583 ± 0.004** |
| EPVT (authors' code, 3002 steps) | 1 | 0.946 | **0.699** |

: ViT-B/16 backbone and EPVT, trap split 1, bias 1.

Paired bootstrap against ViT ERM with the same seed: mine, seed 0: -0.005 [-0.011, +0.001]; mine, seed 1: +0.012 [+0.006, +0.018]; mine, seed 2: +0.028 [+0.022, +0.034]; EPVT, seed 0: +0.116 [+0.105, +0.127].

VIT_TEXT
## 5.5 Where the errors are: per-artifact subgroups

Trap-test AUC inside the subgroups with and without each (inferred) artifact, mean over seeds:

| Artifact | present? | n | ERM | Mine (λ = 1) |
|---|---|---|---|---|
| ruler | yes | 2723 | 0.492 | 0.504 |
| ruler | no | 3458 | 0.693 | 0.704 |
| dark corner | yes | 3453 | 0.611 | 0.618 |
| dark corner | no | 2728 | 0.663 | 0.667 |
| hair | yes | 2055 | 0.585 | 0.601 |
| hair | no | 4126 | 0.564 | 0.571 |
| gel bubble | yes | 1877 | 0.620 | 0.642 |
| gel bubble | no | 4304 | 0.504 | 0.516 |
| gel border | yes | 629 | 0.668 | 0.654 |
| gel border | no | 5552 | 0.547 | 0.564 |
| ink | yes | 395 | 0.699 | 0.727 |
| ink | no | 5786 | 0.553 | 0.569 |
| patches | no | 6062 | 0.532 | 0.547 |

: Trap-test AUC by artifact subgroup, bias 1.

SUBGROUP_TEXT
## 5.6 Do the models react to synthetic artifacts?

Mean change of p(melanoma) when one synthetic artifact is added to the 132 artifact-free trap-test images (seed-1 models trained at bias 1); "flips" is the share of decisions at 0.5 that change:

| Artifact added | ERM: mean Δp | ERM: mean abs Δp | ERM: flips | Mine: mean Δp | Mine: mean abs Δp | Mine: flips |
|---|---|---|---|---|---|---|
| hair | -0.240 | 0.241 | 25.0% | -0.017 | 0.070 | 9.8% |
| ruler | +0.312 | 0.317 | 36.4% | -0.007 | 0.044 | 4.5% |
| ink | -0.050 | 0.062 | 6.1% | -0.030 | 0.039 | 4.5% |
| dark corner | +0.337 | 0.338 | 40.9% | -0.006 | 0.081 | 7.6% |
| gel bubble | +0.037 | 0.051 | 3.0% | +0.005 | 0.028 | 1.5% |
| patch | -0.007 | 0.018 | 0.0% | -0.007 | 0.015 | 2.3% |
| occlusion | -0.040 | 0.060 | 6.1% | -0.020 | 0.046 | 3.8% |

: Artifact-sensitivity test.

SENS_TEXT
**Held-out artifact types.** To see whether invariance reaches an artifact type that was never synthesised, I trained three more models, each without one of the three types that carry the trap bias (seed 0, split 1), and ran the same test:

| Artifact added | ERM | Mine, all types | without rulers | without dark corners | without hair |
|---|---|---|---|---|---|
| hair | -0.272 | -0.025 | -0.030 | -0.024 | **-0.220** |
| ruler | +0.246 | -0.021 | **+0.215** | -0.014 | -0.024 |
| ink | -0.051 | -0.010 | -0.009 | +0.003 | -0.009 |
| dark corner | +0.299 | -0.008 | -0.007 | **+0.299** | +0.017 |
| gel bubble | +0.014 | +0.009 | +0.003 | +0.019 | -0.008 |
| patch | -0.031 | -0.007 | -0.010 | -0.012 | -0.011 |
| occlusion | -0.038 | -0.030 | -0.011 | -0.013 | -0.045 |

: Mean change of p(melanoma); bold = the type that model never saw during training.

Trap-test AUC of these models: without dark corner 0.527, without hair 0.540, without ruler 0.542.

HELDOUT_TEXT
## 5.7 Lesion-grouped splits

After regrouping, no test image shares a lesion with training (0 % in all 60 splits); on average 3473 images change part. The bias survives but is weaker: at bias 1 the ruler correlation is +0.41 in training and -0.24 in test (original +0.49 / -0.39), dark corners +0.38 / -0.29 (original +0.43 / -0.46).

| Method (grouped split 1, bias 1) | seeds | Validation AUC | Trap-test AUC |
|---|---|---|---|
| ERM | 3 | 0.930 ± 0.002 | **0.499 ± 0.030** |
| Consistency, λ = 1 (mine) | 3 | 0.937 ± 0.002 | **0.502 ± 0.042** |

: Lesion-grouped split, mean ± std over seeds.

GROUPED_TEXT
## 5.8 Image source

ISIC 2019 merges images from three clinics' archives (BCN20000, HAM10000 and MSK). The metadata gives the source of each image through its lesion identifier. Share and melanoma rate per source in trap split 1 at bias 1:

| Source | train share | train melanoma rate | test share | test melanoma rate | train rulers | test rulers |
|---|---|---|---|---|---|---|
| BCN | 39% | 30% | 47% | 21% | 20% | 48% |
| HAM | 50% | 7% | 30% | 21% | 5% | 20% |
| MSK | 6% | 35% | 19% | 5% | 38% | 74% |
| other | 4% | 19% | 4% | 27% | 25% | 35% |

: Image source in trap split 1, bias 1.

Ranking the test images only by the melanoma rate of their source in training gives an AUC of 0.419.

| Source | test images | melanomas | ERM AUC | Mine AUC |
|---|---|---|---|---|
| BCN | 2914 | 614 | 0.514 | 0.528 |
| HAM | 1878 | 388 | 0.665 | 0.681 |
| MSK | 1160 | 60 | 0.447 | 0.457 |
| other | 229 | 61 | 0.458 | 0.488 |

: Trap-test AUC within each source (seed 0, split 1).

SOURCE_TEXT
## 5.9 Cost

| Run (Kaggle T4) | seconds / epoch | images / s | GPU memory |
|---|---|---|---|
| ResNet-50 ERM | 53 | 235 | 3.3 GB |
| ResNet-50 consistency (two views) | 140 | 89 (× 2) | 6.2 GB |
| ViT-B/16 ERM | 130 | 95 | 6.2 GB |
| ViT-B/16 consistency (two views) | 257 | 48 (× 2) | 11.0 GB |
| EPVT, released code (13 × 5 per step, 3002 steps) | 423.6 min in total | – | – |

: Training cost per epoch of about 12,400 images (Kaggle T4, 4 vCPUs). ResNet-50 consistency training is limited by artifact synthesis on the CPU; EPVT evaluates on the full validation part after every pass over its smallest domain (116 times).

EPVT_TEXT