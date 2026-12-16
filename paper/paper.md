---
title: "Do synthetic artifact interventions stop dermoscopic melanoma classifiers from relying on artifacts they have never seen?"
subtitle: "Artifact-counterfactual consistency training under artifact shift"
author:
 - "Said Tursunkulov · student ID 230166 · group CS1-23"
 - "Computer Vision research project, Central Asian University · lecturer: Ibragim Atadjanov"
 - "Code: https://github.com/sourtadope/cv-artifact-robust-melanoma"
 - "Project page and demo: http://169.58.187.37:8080/melanoma/"
date: "December 2026 — Category A (reliability and transfer), secondary G (efficiency)"
---

**Abstract.** Dermoscopic melanoma classifiers can learn artifacts such as rulers, dark lens corners and hair as shortcuts. I test whether training a classifier to be invariant to procedurally synthesised artifact counterfactuals (six artifact types drawn outside an estimated lesion mask, with a Jensen–Shannon consistency loss between the clean and the edited view) reduces this reliance, also for artifact types it never saw synthesised. On the trap sets of Bissoto et al., where the artifact–melanoma correlation of training is reversed at test time, a ResNet-50 trained with ERM reaches a validation AUC of 0.95 but a trap-test AUC of only 0.540 ± 0.018 over three seeds. My method reaches 0.555 ± 0.013, and across five trap splits and with a ViT-B/16 backbone the sign of its difference to ERM changes. EPVT, run from its authors' code and told the artifact domain of every training image, reaches 0.699 (ViT-B/16, one run), 0.116 above ERM with the same backbone. The models do become invariant to the synthetic artifacts they were trained with (ERM shifts p(melanoma) by +0.31 for an added ruler, my model by less than 0.01), but a model that never saw synthetic rulers reacts to them almost as strongly as ERM: the invariance is specific to each drawn type. An image-source analysis shows a second reason for the failure: the trap sets also reverse the association between melanoma and the archive an image comes from (the archive alone ranks the test images with AUC 0.42), and the models follow it. Finally, 42–49 % of the trap test images share a lesion with a training image; on lesion-grouped splits both models end at chance. Code, logs and all result files are public.


# 1 Introduction

Deep classifiers for dermoscopic melanoma detection reach expert-level accuracy on public benchmarks, but part of that accuracy can come from things that are not the lesion. Rulers, ink marks, dark vignetting from the dermatoscope, gel bubbles and colour calibration patches appear with different frequencies for benign and malignant lesions in public data, and a model can learn them as shortcuts. Winkler et al. [6] showed that surgical ink markings alone raise a commercial network's melanoma scores, and Bissoto et al. [1] showed that models trained on images in which the lesion is hidden still score far above chance.

Two families of remedies exist. *Domain-generalisation* methods treat artifact groups as domains: EPVT [3] learns one prompt per artifact domain in a vision transformer and reports gains on out-of-distribution dermoscopy sets. *Augmentation* methods change the image: Bissoto et al. [2] built "trap sets" in which the artifact–label correlation is reversed between training and test, and found that standard augmentations and domain-generalisation algorithms recover only part of the drop. What has not been tested, to my knowledge, is whether making a model **invariant to synthetic copies** of artifacts also makes it ignore the **real** artifacts that carry the bias — including artifact types that were never synthesised.

**Research question.** Does training with procedurally synthesised artifact counterfactuals and a prediction-consistency loss reduce artifact-shortcut reliance in melanoma classification, compared with ERM and EPVT under the same backbone and data?

**Contributions.** (i) A procedural synthesiser for six dermoscopic artifact types that places artifacts outside an estimated lesion mask, and a consistency objective that compares the same augmented view with and without them. (ii) An audit of the public trap-set protocol: the positive label is exactly melanoma, but **42–49 % of the test images share a lesion with a training image**; I provide lesion-grouped splits. (iii) A controlled evaluation on the trap sets with seeds, five splits, two backbones, EPVT as baseline, paired bootstrap intervals, per-artifact subgroups, an artifact-sensitivity test with held-out artifact types and an image-source analysis, reported including the negative outcome and the reasons for it.

# 2 Related work

**Artifacts as shortcuts in dermoscopy.** Winkler et al. [6] measured the effect of skin markings on a deployed CNN. Bissoto et al. [1] annotated seven artifact types for 2,594 ISIC 2018 images and showed that models exploit them; in [2] they inferred the same labels for ISIC 2019 and released trap sets at six bias levels. Reveal-to-Revise [4] finds and removes artifact concepts with explanation methods. Artifact-aware prompting continues in recent work [5].

**Domain generalisation.** EPVT [3] groups training images into artifact domains (clean, dark corner, hair, gel bubble, ruler) and learns domain prompts in a ViT-B/16, built on DomainBed. I use EPVT's released code as the strongest baseline.

**Consistency regularisation.** Penalising the divergence between predictions for an image and an augmented copy (e.g. the Jensen–Shannon term of AugMix [14]) is a standard way to obtain invariance. My objective applies this idea to *artifact counterfactuals*: the two views differ only by inserted artifacts, so the invariance is targeted at the shortcut rather than at generic corruptions.

# 3 Method

## 3.1 Artifact synthesiser

Given an RGB image $x$, a lesion mask $M$ is estimated by Otsu thresholding of a blurred grey image, keeping the dark component nearest to the centre and dilating it by 6 % of the image side (fallback: a central ellipse). Every artifact is alpha-blended **only outside $M$**, so the lesion itself and therefore the label are unchanged. Six types are drawn procedurally with random size, colour, position and count:

* **hair** – 4–18 dark quadratic Bézier strands, 1–2 px wide;
* **ruler** – a light or dark strip with millimetre ticks along one image border, rotated by up to ±8°;
* **ink** – a violet, blue, black or green marker stroke, or 1–4 dots;
* **dark corner** – a circular vignette of radius 0.62–0.82 of the half-diagonal;
* **gel bubble** – 1–6 translucent circles with a bright rim and a specular highlight;
* **colour patch** – a saturated disc or square near one corner.

A generic **grey occlusion** (1–4 rectangles, also outside $M$) is used only as a control. Synthesis takes about 5 ms per 256-px image on one CPU core. Figure 1 shows the output on real ISIC 2019 images.

![Synthetic artifacts on real ISIC 2019 training images (from `make_gallery.py`). Columns: original, estimated lesion mask (green), hair, ruler, ink, dark corner, gel bubble, colour patch, grey occlusion (control).](fig_gallery.jpg){width=100%}

## 3.2 Counterfactual consistency objective

For each training image the data loader draws one random augmentation $a$ (flips, random-resized crop, rotation up to 45°, hue jitter — the same augmentation as EPVT) and 1–2 artifact types $k$. It returns $x_a = a(x)$ and $x'_a = a(A_k(x))$: the random state of $a$ is replayed with the same seed, so the two views differ **only** by the inserted artifacts. With the model's softmax output $p(\cdot)$,

$$\mathcal{L} = \mathrm{CE}(p(x_a), y) + \mathrm{CE}(p(x'_a), y) + \lambda\, \mathrm{JS}\big(p(x_a)\,\|\,p(x'_a)\big).$$

$\lambda = 1$ was fixed in advance; $\lambda = 0$ keeps the synthetic artifacts but drops the consistency term (ablation a). Replacing the six types by grey occlusion gives ablation (b), and removing one type from synthesis gives the held-out-type test. Both views of a batch go through the network in one forward pass.

# 4 Experimental setup

**Data.** ISIC 2019 training set (25,331 images from BCN20000 [10], HAM10000 [9] and MSK [8]), downloaded from the official archive and resized to a shorter side of 256 px. The trap sets of [2] use the 20,599 images without carcinoma classes, with six bias levels (0, 0.3, 0.5, 0.7, 0.9, 1) and ten random splits each (≈ 12.4k train / 2.1k validation / 6.2k test). Trap split 1 at bias 1, used for the main comparison, has 12,359 training images (2,250 melanomas), 2,059 validation images (368) and 6,181 test images (1,123). Artifact presence is the inferred label of [2], binarised at 0.6.

**Audit of the protocol (before any training).**
(1) *Label.* `label = 1` corresponds exactly to MEL in the official ground truth (3,741 of 3,741 positives; no MEL labelled 0).
(2) *Bias.* The artifact–label correlation behaves as designed (Figure 2): for the ruler it grows from 0.14 at bias 0 to 0.49 at bias 1 in training and validation and is reversed to −0.39 in the test part; dark corners go from 0.43 to −0.46; hair is negatively correlated with melanoma (−0.28 → +0.34). The validation part has the training bias, so model selection on validation (which I use for every method) favours shortcut models.
(3) *Lesion leakage.* Using the `lesion_id` of the ISIC 2019 metadata (known for 23,247 images, 11,847 lesions), **48.9 % of the test images at bias 0 and 41.7 % at bias 1 share a lesion with a training image** (mean of ten splits), and about 1,000 validation images per split do as well. In-distribution numbers on these splits are therefore optimistic. `make_grouped_splits.py` moves every lesion with all its images into the part that already holds most of them, which removes the overlap completely.
(4) *Engineering.* 2,071 split images are stored as `<id>_downsampled.jpg`; the official download location has moved. Both are handled in the code.

![Artifact–label correlation in the trap sets: training (solid) and test (dashed) parts, mean of ten splits per bias level.](fig_bias.png){width=78%}

**Models and training.** ResNet-50 with torchvision ImageNet weights, a two-class head, AdamW (backbone lr $10^{-4}$, head $10^{-3}$, weight decay $10^{-4}$), one-cycle cosine schedule, batch 64, mixed precision, 8 epochs; evaluation resizes to 224 × 224. ViT-B/16 (the backbone of EPVT) uses the same recipe with backbone lr $2 \cdot 10^{-5}$. The checkpoint with the best validation ROC-AUC is kept. ERM and my method share everything except the objective. The main comparison uses trap split 1 at bias 1 with seeds 0–2; trap splits 2–5 (seed 0), the lesion-grouped split and the ViT backbone test whether the outcome depends on the split, the leakage or the architecture.

**Baseline EPVT.** The released code [3] is run unchanged except for the authors' hard-coded paths. I re-implemented its artifact-domain grouping so that every bias level can be used; on bias 0 / split 1 it reproduces the authors' domain file for 12,343 of 12,343 images. The published batch of 26 images per domain (130 per step) does not fit the 16 GB of a T4, so I use 13 per domain and twice the published number of steps (3,002 instead of 1,501), which shows the model the same number of images. The released test script only covers external datasets and applies the *training* augmentation at test time; I evaluate the saved EPVT model on the trap validation and test parts with EPVT's own model class and its deterministic resize to 224 × 224, which is also the transform used for all other models (`src/epvt_eval.py`).

**Fairness of the comparison.** ERM, my method and the controls below share the data, the backbone and its ImageNet weights, the augmentation, the optimiser and the eight epochs, and they are selected on the same validation part. Three differences remain and could affect the result. (i) My method passes two views of every image through the network, so per epoch it does twice the forward passes of ERM and 2.6 times the wall-clock time (see the cost table in the results). (ii) EPVT is given extra input that the others do not have: the artifact domain of every training image. (iii) EPVT follows its own recipe: its learning rates, prompts and 3,002 steps of 65 images, i.e. about 195k training images seen, against about 99k (8 epochs × 12,359) for ERM; on one T4 it trained for 7.1 hours against roughly 20 minutes for ViT-B/16 ERM.

**Controls that isolate the change.** (a) λ = 0: the same synthetic artifacts as plain augmentation, without the consistency term. (b) Grey occlusion: the consistency objective with grey rectangles instead of artifacts, so the artifacts themselves are removed from the method. (c) To separate EPVT's two ingredients, ERM with EPVT's *sampling* but without its prompts: every batch holds 13 images from each of EPVT's five artifact domains, drawn with replacement (`--balance`, batch 65), exactly as EPVT's per-domain loaders do. Each control is run with seeds 0–2 (ResNet-50) and compared with ERM of the same seed by paired bootstrap; (c) also with ViT-B/16, seed 0.

**Held-out artifact types.** Three further models are trained with my method while one of the three bias-carrying types (ruler, dark corner, hair) is removed from synthesis. The sensitivity test below then shows whether invariance reaches the type the model never saw synthesised.

**Image source.** The ISIC 2019 metadata identifies the archive of each image through the prefix of its lesion identifier (BCN, HAM, MSK; MSK images are also the `_downsampled` ones); 826 images without an identifier form an "other" group. I report each archive's share and melanoma rate in the trap parts and the AUC of the trained models within each archive.

**Metrics.** ROC-AUC on the trap test part (primary), balanced accuracy at 0.5; paired bootstrap (1,000 resamples of the test images) of the AUC difference to ERM trained with the same seed; AUC within subgroups of the test part with and without each artifact; and an **artifact-sensitivity test**: for the artifact-free test images (all inferred artifact scores below 0.3; at most 500), the change of $p(\text{melanoma})$ when one synthetic artifact type is added (mean signed change, mean absolute change, rate of decisions flipping at 0.5).

**Compute.** Free Kaggle notebooks with one NVIDIA T4 (16 GB) and 4 vCPUs; every run is a notebook whose full log is kept.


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

The other splits repeat the pattern of the seeds. ERM ends between 0.504 and 0.534 on splits 2–5 and my method between 0.508 and 0.546; every paired interval excludes zero, but two splits favour my method (+0.030 and +0.015) and two favour ERM (−0.012 and −0.023). Together with split 1, my method is ahead on two of five splits. The re-run of split 1 reproduced the earlier ERM and consistency results to the last digit, so the training is deterministic for a fixed seed and the spread comes from the seed and the split, not from noise in a single run.

## 5.4 ViT-B/16 and EPVT

EPVT is built on ViT-B/16, so I repeated ERM and my method with that backbone (same recipe, learning rate 2·10⁻⁵) and ran EPVT from its released code (Section 4). Trap split 1, bias 1:

| Method (ViT-B/16) | runs | Validation AUC | Trap-test AUC |
|---|---|---|---|
| ERM | 3 | 0.953 ± 0.000 | **0.571 ± 0.014** |
| Consistency, λ = 1 (mine) | 3 | 0.954 ± 0.001 | **0.583 ± 0.004** |
| EPVT (authors' code, 3002 steps) | 1 | 0.946 | **0.699** |

: ViT-B/16 backbone and EPVT, trap split 1, bias 1.

Paired bootstrap against ViT ERM with the same seed: mine, seed 0: -0.005 [-0.011, +0.001]; mine, seed 1: +0.012 [+0.006, +0.018]; mine, seed 2: +0.028 [+0.022, +0.034]; EPVT, seed 0: +0.116 [+0.105, +0.127].

With ViT-B/16 ERM and my method again reach a validation AUC of about 0.95 and stay close to chance on the trap test, a little higher than with ResNet-50 (ERM 0.571 ± 0.014). My method reaches 0.583 ± 0.004: 0.005 below ERM for seed 0 (interval includes zero) and 0.012 and 0.028 above it for seeds 1 and 2, an average advantage of the same small size as with ResNet-50. EPVT is the one method that clearly moves: 0.699 on the trap test with a slightly lower validation AUC (0.946), 0.116 above ViT ERM trained with the same seed (95 % CI 0.105 to 0.127). It needed 7.1 hours of training, against under an hour per seed for the other ViT models. EPVT differs from my method in more than its prompts. It is told the artifact domain of every training image, using the same inferred labels that define the trap bias; it draws the same number of images from each of the five domains in every step, which changes how often each artifact meets each label; and it trains on about twice as many images with its own augmentation. One run cannot separate these factors; the DomainBed ERM baseline with the same domain-balanced sampling, shipped with EPVT, is the experiment that would.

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

The small average gain of my method is spread evenly over the subgroups (about +0.01 in most of them) instead of being concentrated where the artifacts are. Inside the ruler subgroup both models are at chance (0.492 and 0.504), while without rulers they reach 0.693 and 0.704. A ruler that is present in every image of a subgroup cannot help or hurt the ranking inside it, so this gap points to differences between the images that carry rulers and the others (for example their source), not to the ruler itself.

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

Only 132 trap-test images have no inferred artifact (all scores below 0.3), so all of them are used. ERM reacts strongly, and in the direction of its training bias: an added ruler raises p(melanoma) by 0.31 on average and a dark corner by 0.34, flipping 36 % and 41 % of the decisions, while added hair, which is negatively correlated with melanoma in training, lowers it by 0.24. My model barely moves (mean change between −0.03 and +0.005, at most 10 % flips). Synthetic artifacts therefore do trigger the shortcut that ERM learned from real artifacts, and the consistency objective removes that reaction.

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

The invariance does not reach the held-out type. Each of the three models ignores the types it was trained with (mean change at most 0.03 in absolute value) but reacts to the missing type almost like ERM: the model that never saw synthetic rulers moves by +0.215 when a ruler is added (ERM +0.246; 27 % of decisions flip, ERM 33 %), the one without dark corners by +0.299 (ERM +0.299), the one without hair by −0.220 (ERM −0.272). Their trap-test AUCs (0.542, 0.527 and 0.540) are in the range of the full model (0.541 with the same seed). The consistency objective learns one invariance per synthesised type, in effect "ignore these drawings", not a general rule to ignore what lies outside the lesion. For artifact types a model has never seen, the answer to the research question is therefore no.

## 5.7 Lesion-grouped splits

After regrouping, no test image shares a lesion with training (0 % in all 60 splits); on average 3473 images change part. The bias survives but is weaker: at bias 1 the ruler correlation is +0.41 in training and -0.24 in test (original +0.49 / -0.39), dark corners +0.38 / -0.29 (original +0.43 / -0.46).

| Method (grouped split 1, bias 1) | seeds | Validation AUC | Trap-test AUC |
|---|---|---|---|
| ERM | 3 | 0.930 ± 0.002 | **0.499 ± 0.030** |
| Consistency, λ = 1 (mine) | 3 | 0.937 ± 0.002 | **0.502 ± 0.042** |

: Lesion-grouped split, mean ± std over seeds.

Over three seeds, both models end at chance on the lesion-grouped split (ERM 0.499 ± 0.030, mine 0.503 ± 0.042), 0.04–0.05 below the published split (0.540 and 0.555), although the bias of the regrouped split is weaker. Validation AUC drops less, to about 0.93. The lesion overlap thus makes the published trap test look easier: a model can recognise a test lesion it has already seen in training, whatever artifacts the image carries. The comparison between the methods does not change.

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

The archive cue is reversed in the same way as the artifacts. In training, BCN and MSK images are melanoma-heavy (30 % and 35 %) and HAM images mostly benign (7 %); in the test part MSK is almost entirely benign (5 %) and HAM has 21 % melanomas. MSK images make up 6 % of the training part but 19 % of the test part, and 74 % of those test images carry a ruler. Ranking the test images only by the melanoma rate of their archive in training gives an AUC of 0.419, well below chance. The models behave accordingly: their mean p(melanoma) on MSK test images is 0.44 although only 5 % are melanomas, against 0.21 on HAM, and inside MSK their ranking is below chance (0.45). Inside HAM, where the archive cue is constant, both reach 0.66–0.68, higher than their overall trap-test AUC. Part of what fails on the trap test is therefore a dataset-of-origin shortcut that is entangled with the artifacts but not reducible to them, and no artifact synthesiser can remove it.

## 5.9 Cost

| Run (Kaggle T4) | seconds / epoch | images / s | GPU memory |
|---|---|---|---|
| ResNet-50 ERM | 53 | 235 | 3.3 GB |
| ResNet-50 consistency (two views) | 140 | 89 (× 2) | 6.2 GB |
| ViT-B/16 ERM | 130 | 95 | 6.2 GB |
| ViT-B/16 consistency (two views) | 257 | 48 (× 2) | 11.0 GB |
| EPVT, released code (13 × 5 per step, 3002 steps) | 423.6 min in total | – | – |

: Training cost per epoch of about 12,400 images (Kaggle T4, 4 vCPUs). ResNet-50 consistency training is limited by artifact synthesis on the CPU; EPVT evaluates on the full validation part after every pass over its smallest domain (116 times).

**EPVT on a T4.** With the published batch (26 images × 5 artifact domains) the released code runs out of the 16 GB of a T4. With 13 images per domain and 3,002 steps (the same number of training images as the published configuration) the run took 423.6 minutes. The code evaluates the validation part after every pass over its smallest domain (the ruler domain, 350 images at bias 1), 116 times in total, and its validation AUC rose to 0.946 at the last evaluation. Its trap-test evaluation first failed on a bookkeeping bug of the released code (the checkpoint records four domains while prompts are trained for five); `src/epvt_eval.py` reads the number of domains from the saved prompts instead.


# 6 Discussion

**The answer to the research question is no, and the experiments show two separate reasons.** Training with synthetic artifact counterfactuals and a consistency loss did not reliably reduce the reliance on real artifacts on the trap sets, and it falls far short of EPVT, the baseline that is told the artifact domains (0.699 against 0.583 with the same backbone). Over three seeds the mean trap-test AUC is 0.555 ± 0.013 for my method and 0.540 ± 0.018 for ERM; the paired difference ranges from -0.021 to +0.033 between seeds, changing sign, and ERM alone varies between 0.528 and 0.561 with the seed. The seed matters more than the method. On trap splits 2–5 (seed 0) the difference to ERM ranges from -0.023 to +0.030; my method is ahead on 2 of 4 splits. With ViT-B/16 the picture is the same for ERM and my method: ERM reaches 0.571 ± 0.014 and my method 0.583 ± 0.004 (3 seeds); only EPVT, the domain-generalisation baseline that is told the artifact domains, moves clearly, to 0.699. Apart from EPVT, all models stay close to chance on the reversed test, far below their validation AUC of about 0.95.

**First reason: the invariance is learned, but only for what was drawn.** The sensitivity test shows that, as far as standard training is concerned, the synthetic artifacts are not a different feature from the real ones: ERM reacts to my rulers, dark corners and hair exactly in the direction of its training bias. My model stops reacting to them. The held-out experiment shows the limit of this invariance: a model that never saw synthetic rulers reacts to an added ruler almost as strongly as ERM, and the same holds for dark corners and hair. The consistency loss teaches one invariance per synthesised type, not a general rule to ignore whatever lies outside the lesion. An artifact type that the synthesiser does not cover, or covers badly, stays a shortcut.

**Second reason: the trap test punishes more than the artifacts.** The trap sets are built by resampling on artifact labels, and artifacts are tied to the archive an image comes from. The image-source analysis shows that the archive–melanoma association is reversed together with the artifacts (the archive alone ranks the trap-test images with an AUC of 0.42), that the models' predictions follow the training melanoma rate of each archive, and that inside the one archive where this cue is constant (HAM10000) they rank clearly better than overall. The per-artifact subgroups point the same way: inside the ruler subgroup, where the ruler itself is constant, both models are at chance. An archive brings its own colour calibration, resolution and framing, which no artifact synthesiser touches. Even a perfectly artifact-invariant model would therefore not recover fully on this benchmark: part of what the trap sets measure is a dataset-of-origin shortcut.

**What EPVT has that my method lacks: the artifact labels.** EPVT uses, for every training image, the inferred artifact domain that also defines the trap bias, and it balances the domains in every batch. My method never sees these labels; it only learns that drawn artifacts should not matter. The large gap suggests that explicit knowledge of the bias attribute, or simply re-balancing the training data by it, is what helps on this benchmark, and that invariance to synthetic look-alikes is no substitute. Because the trap test is defined through the same labels, EPVT's gain may also partly reflect that it is tuned to exactly the attribute the benchmark reverses; on external data the comparison could look different.

**Model selection rewards the shortcut.** The validation part carries the training bias, so the selected checkpoint is the one that uses the shortcut best, and the variants with synthetic artifacts reach a slightly higher validation AUC than ERM. This protocol is the one of [2] and is what a practitioner without a debiased validation set would do, so I kept it; a small debiased validation set is the obvious next step.

**The lesion leakage makes the published test easier.** About 42–49 % of the trap test images share a lesion with a training image. On the lesion-grouped split, where the overlap is removed, both models end at chance over three seeds (0.499 and 0.503), about 0.04–0.05 below the published split, so the overlap makes the published trap test look easier than it is. The comparison between the methods does not change.

**Cost.** Consistency training needs two forward passes per image and synthesises artifacts on the CPU; on a Kaggle T4 with 4 vCPUs it is 2.6× slower than ERM per epoch for ResNet-50 (140 s vs 53 s) and twice as slow for ViT-B/16 (257 s vs 130 s). EPVT with its released code needed 7.1 hours for 3,002 steps on the same GPU. For my method the extra cost buys nothing in this setting; EPVT's gain costs about seven times the training time of the other ViT-B/16 runs.

# 7 Limitations

* **Splits and seeds.** The main comparison uses trap split 1 with three seeds; the other trap splits have one seed each, and the bootstrap intervals cover only the sampling of test images.
* **Inferred artifact labels.** Subgroups, EPVT's domains and the definition of "artifact-free" images use the automatically inferred labels of [2], binarised at 0.6; they contain errors, especially for rare types.
* **EPVT settings.** EPVT ran once (one seed, one split), with half the published batch per domain and twice the steps on a single T4; its result may differ with the published configuration and more seeds, and I did not separate the effect of its prompts from that of its domain-balanced sampling.
* **Image source.** The archive is read from lesion identifiers; images without one form a small "other" group. I measured the archive cue but did not remove it.
* **No external test sets.** Derm7pt and PH2 require registration, so out-of-distribution transfer was not measured.

# 8 Conclusion

I built a procedural synthesiser for six dermoscopic artifact types and trained melanoma classifiers to be invariant to synthetic artifact counterfactuals. The method does what it is trained to do and no more: the models stop reacting to the synthetic artifacts they were trained with, they keep reacting to a type left out of training as strongly as standard training does, and on the artifact trap sets of Bissoto et al. the gain is small and its sign depends on the seed and the split, for ResNet-50 and for ViT-B/16. Two findings explain why. Invariance learned this way is specific to each drawn artifact, and the trap sets reverse not only the artifacts but also the archive an image comes from, a cue the models use and that no synthesiser can remove. EPVT, which is told the artifact domain of every training image, reaches 0.70 where ERM and my method stay below 0.59 with the same backbone: on this benchmark, knowing the bias attribute helps where synthetic invariance does not. Along the way I found that 42–49 % of the trap test images share a lesion with training images and released lesion-grouped splits. My reading is that synthetic interventions on added artifacts are not enough against shortcuts learned from real data; separating EPVT's prompts from its domain-balanced sampling, removing real artifacts, controlling for the image source and selecting models on a debiased validation set are the next experiments.

# Author contribution and use of AI assistance

**Contribution.** This is a one-person project. I, Said Tursunkulov (ID 230166, group CS1-23), am its only member and am responsible for all of it: the choice of the problem and the research question, the experiment plan and the decisions taken along the way (for example to add lesion-grouped splits after the leakage check), running the experiments on my Kaggle account, checking the results, and the interpretation in this paper.

**AI assistance.** I used Claude (Anthropic), an AI assistant, extensively in this project. It wrote most of the code in the repository, prepared and launched the Kaggle notebooks through my browser, ran the analyses, and drafted the text of this paper, the poster and the project page. I reviewed the code, the results and the text, and I take responsibility for them. No other external help was used. Reused data, code and models are credited in the references and below.


# References

[1] A. Bissoto, E. Valle, S. Avila. Debiasing skin lesion datasets and models? Not so fast. *CVPR Workshops (ISIC Skin Image Analysis)*, 2020. doi:10.1109/CVPRW50498.2020.00378.

[2] A. Bissoto, C. Barata, E. Valle, S. Avila. Artifact-based domain generalization of skin lesion models. *ECCV 2022 Workshops (ISIC Skin Image Analysis)*, LNCS, Springer. doi:10.1007/978-3-031-25069-9_10.

[3] S. Yan, C. Liu, Z. Yu, L. Ju, D. Mahapatra, V. Mar, M. Janda, P. Soyer, Z. Ge. EPVT: Environment-aware prompt vision transformer for domain generalization in skin lesion recognition. *MICCAI 2023*, LNCS, Springer. doi:10.1007/978-3-031-43990-2_24.

[4] F. Pahde, M. Dreyer, W. Samek, S. Lapuschkin. Reveal to revise: An explainable AI life cycle for iterative bias correction of deep models. *MICCAI 2023*, LNCS, Springer. doi:10.1007/978-3-031-43895-0_56.

[5] X. Jia, W. Zhang, S. Xu, C. Fan. Artifact-aware prompt learning for domain generalization. *MICCAI 2026*.

[6] J. K. Winkler, C. Fink, F. Toberer, et al. Association between surgical skin markings in dermoscopic images and diagnostic performance of a deep learning convolutional neural network for melanoma recognition. *JAMA Dermatology*, 155(10):1135–1141, 2019. doi:10.1001/jamadermatol.2019.1735.

[7] A. Kozachok, I. Latyshev, E. Karpulevich, E. Kozachok, E. Ushakov, O. Samovarov. Searching for robust augmentations to improve out-of-domain generalization in dermoscopic skin cancer classification. arXiv:2607.26765, 2026 (preprint).

[8] N. C. F. Codella et al. Skin lesion analysis toward melanoma detection: A challenge at the 2017 ISBI, hosted by ISIC. *IEEE ISBI*, 2018. doi:10.1109/ISBI.2018.8363547.

[9] P. Tschandl, C. Rosendahl, H. Kittler. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5:180161, 2018. doi:10.1038/sdata.2018.161.

[10] M. Combalia et al. BCN20000: Dermoscopic lesions in the wild. arXiv:1908.02288, 2019 (preprint).

[11] J. Kawahara, S. Daneshvar, G. Argenziano, G. Hamarneh. Seven-point checklist and skin lesion classification using multitask multimodal neural nets. *IEEE JBHI*, 23(2):538–546, 2019. doi:10.1109/JBHI.2018.2824327.

[12] T. Mendonça, P. M. Ferreira, J. S. Marques, A. R. S. Marcal, J. Rozeira. PH2 – A dermoscopic image database for research and benchmarking. *IEEE EMBC*, 2013. doi:10.1109/EMBC.2013.6610779.

[13] A. G. C. Pacheco et al. PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief*, 32:106221, 2020. doi:10.1016/j.dib.2020.106221.

[14] D. Hendrycks, N. Mu, E. D. Cubuk, B. Zoph, J. Gilmer, B. Lakshminarayanan. AugMix: A simple data processing method to improve robustness and uncertainty. *ICLR*, 2020. arXiv:1912.02781.

**Code and data.** Code, configuration, logs and every result file: https://github.com/sourtadope/cv-artifact-robust-melanoma. ISIC 2019 (CC-BY-NC) from https://challenge.isic-archive.com/data; trap sets and inferred artifact labels from https://github.com/alceubissoto/artifact-generalization-skin (pinned commit 54b20fb); EPVT from https://github.com/SiyuanYan1/EPVT (commit 8d46593). The external repositories have no licence file, so they are fetched by script and cited, not redistributed.
