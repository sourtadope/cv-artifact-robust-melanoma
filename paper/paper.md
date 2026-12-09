---
title: "Do synthetic artifact interventions stop dermoscopic melanoma classifiers from relying on artifacts they have never seen?"
subtitle: "Artifact-counterfactual consistency training under artifact shift"
author:
  - "Said Tursunkulov · student ID 230166 · group CS1-23"
  - "Computer Vision research project, Central Asian University · lecturer: Ibragim Atadjanov"
date: "December 2026 — Category A (reliability and transfer), secondary G (efficiency)"
---

**Abstract.** Dermoscopic melanoma classifiers can learn artifacts such as rulers, dark corners and hair as shortcuts. I test whether training a ResNet-50 to be invariant to procedurally synthesised artifact counterfactuals (six artifact types drawn outside an estimated lesion mask, with a Jensen–Shannon consistency loss between the clean and the artifact view) reduces this reliance. On the trap sets of Bissoto et al., where the artifact–melanoma correlation of training is reversed at test time, ERM trained at the highest bias reaches a validation AUC of 0.95 but a trap-test AUC of only 0.540 ± 0.018 over three seeds. My method reaches 0.555 ± 0.013, and the paired difference changes sign between seeds (−0.021 to +0.033). It does remove the reaction to synthetic artifacts: ERM shifts p(melanoma) by +0.31 for an added ruler and +0.34 for a dark corner, my model by less than 0.01 on average. This invariance does not turn into a reliable gain under real artifact shift. I also find that 42–49 % of the trap test images share a lesion with a training image; on lesion-grouped splits both models fall below chance (0.465 and 0.456, one seed). Code, logs and all result files are public.


# 1 Introduction

Deep classifiers for dermoscopic melanoma detection reach expert-level accuracy on public benchmarks, but part of that accuracy can come from things that are not the lesion. Rulers, ink marks, dark vignetting from the dermatoscope, gel bubbles and colour calibration patches appear with different frequencies for benign and malignant lesions in public data, and a model can learn them as shortcuts. Winkler et al. [6] showed that surgical ink markings alone raise a commercial network's melanoma scores, and Bissoto et al. [1] showed that models trained on images in which the lesion is hidden still score far above chance.

Two families of remedies exist. *Domain-generalisation* methods treat artifact groups as domains: EPVT [3] learns one prompt per artifact domain in a vision transformer and reports gains on out-of-distribution dermoscopy sets. *Augmentation* methods change the image: Bissoto et al. [2] built "trap sets" in which the artifact–label correlation is reversed between training and test, and found that standard augmentations and domain-generalisation algorithms recover only part of the drop. What has not been tested, to my knowledge, is whether making a model **invariant to synthetic copies** of artifacts also makes it ignore the **real** artifacts that carry the bias — including artifact types that were never synthesised.

**Research question.** Does training with procedurally synthesised artifact counterfactuals and a prediction-consistency loss reduce artifact-shortcut reliance in melanoma classification, compared with ERM and EPVT under the same backbone and data?

**Contributions.** (i) A procedural synthesiser for six dermoscopic artifact types that places artifacts outside an estimated lesion mask, and a consistency objective that compares the same augmented view with and without them. (ii) An audit of the public trap-set protocol: the positive label is exactly melanoma, but **42–49 % of the test images share a lesion with a training image**; I provide lesion-grouped splits. (iii) A controlled evaluation on the trap sets with seeds, paired bootstrap intervals, per-artifact subgroups and an artifact-sensitivity test, reported including the negative outcome.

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

**Data.** ISIC 2019 training set (25,331 images from BCN20000 [10], HAM10000 [9] and MSK [8]), downloaded from the official archive and resized to a shorter side of 256 px. The trap sets of [2] use the 20,599 images without carcinoma classes, with six bias levels (0, 0.3, 0.5, 0.7, 0.9, 1) and ten random splits each (≈ 12.4k train / 2.1k validation / 6.2k test). Artifact presence is the inferred label of [2], binarised at 0.6.

**Audit of the protocol (before any training).**
(1) *Label.* `label = 1` corresponds exactly to MEL in the official ground truth (3,741 of 3,741 positives; no MEL labelled 0).
(2) *Bias.* The artifact–label correlation behaves as designed (Figure 2): for the ruler it grows from 0.14 at bias 0 to 0.49 at bias 1 in training and validation and is reversed to −0.39 in the test part; dark corners go from 0.43 to −0.46; hair is negatively correlated with melanoma (−0.28 → +0.34). The validation part has the training bias, so model selection on validation (which I use for every method) favours shortcut models.
(3) *Lesion leakage.* Using the `lesion_id` of the ISIC 2019 metadata (known for 23,247 images, 11,847 lesions), **48.9 % of the test images at bias 0 and 41.7 % at bias 1 share a lesion with a training image** (mean of ten splits), and about 1,000 validation images per split do as well. In-distribution numbers on these splits are therefore optimistic. `make_grouped_splits.py` moves every lesion with all its images into the part that already holds most of them, which removes the overlap completely.
(4) *Engineering.* 2,071 split images are stored as `<id>_downsampled.jpg`; the official download location has moved. Both are handled in the code.

![Artifact–label correlation in the trap sets: training (solid) and test (dashed) parts, mean of ten splits per bias level.](fig_bias.png){width=78%}

**Models and training.** ResNet-50 with torchvision ImageNet weights, a two-class head, AdamW (backbone lr $10^{-4}$, head $10^{-3}$, weight decay $10^{-4}$), one-cycle cosine schedule, batch 64, mixed precision, 8 epochs; evaluation resizes to 224 × 224. The checkpoint with the best validation ROC-AUC is kept. ERM and my method share everything except the objective.

**Baseline EPVT.** The released code [3] is run unchanged except for the authors' hard-coded paths. I re-implemented its artifact-domain grouping so that every bias level can be used; on bias 0 / split 1 it reproduces the authors' domain file for 12,343 of 12,343 images. The released evaluation scripts apply the *training* augmentation at test time, so I evaluate every method with the same deterministic transform.

**Metrics.** ROC-AUC on the trap test part (primary), balanced accuracy at 0.5; paired bootstrap (1,000 resamples of the test images) of the AUC difference to ERM trained with the same seed; AUC within subgroups of the test part with and without each artifact; and an **artifact-sensitivity test**: for the artifact-free test images (all inferred artifact scores below 0.3; at most 500), the change of $p(\text{melanoma})$ when one synthetic artifact type is added (mean signed change, mean absolute change, rate of decisions flipping at 0.5).

**Compute.** Free Kaggle notebooks with one NVIDIA T4 (16 GB) and 4 vCPUs.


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

## 5.3 Where the errors are: per-artifact subgroups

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

## 5.4 Do the models react to synthetic artifacts?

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

## 5.5 Lesion-grouped splits

After regrouping, no test image shares a lesion with training (0 % in all 60 splits); on average 3473 images change part. The bias survives but is weaker: at bias 1 the ruler correlation is +0.41 in training and -0.24 in test (original +0.49 / -0.39), dark corners +0.38 / -0.29 (original +0.43 / -0.46).

| Method (grouped split 1, bias 1, seed 0) | Validation AUC | Trap-test AUC |
|---|---|---|
| ERM | 0.930 | **0.465** |
| Consistency, λ = 1 (mine) | 0.935 | **0.456** |

: Lesion-grouped split.

On the lesion-grouped split both models fall **below chance** on the trap test (ERM 0.465, mine 0.456), although the bias of this split is weaker than that of the original one. Validation AUC drops much less (0.930 and 0.935, against 0.949 and 0.954 on the original split). This suggests that the lesion overlap makes the original trap test look easier: a model can recognise a test lesion it has already seen in training, whatever artifacts the image carries. With one seed and a different composition of the three parts this is an indication, not a measurement of the leakage effect. The comparison of the two methods does not change: mine is 0.009 below ERM.

## 5.6 Image source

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

## 5.7 Cost

| Run (Kaggle T4) | seconds / epoch | images / s | GPU memory |
|---|---|---|---|
| ResNet-50 ERM | 54 | 228 | 3.3 GB |
| ResNet-50 consistency (two views) | 145 | 85 (× 2) | 6.2 GB |
| ViT-B/16 ERM | 130 | 95 | 6.2 GB |

: Training cost. Consistency training is limited by artifact synthesis on 4 vCPUs, not by the GPU.

**EPVT on a T4.** With the published batch (26 images × 5 artifact domains) the released EPVT code runs out of the 16 GB of a T4. With 13 images per domain and the path fixes described in Section 4 it runs end to end: a 51-step pilot on bias 0 / split 1 finished with exit code 0 in 7.9 min, including the ViT-B/16 weight download and the evaluation. Scores after 51 steps are not meaningful, so I do not report them; a full EPVT training run is the first item of future work.


# 6 Discussion

**The answer to the research question is mostly no.** On the trap sets, training with synthetic artifact counterfactuals and a consistency loss did not reliably reduce the reliance on real artifacts. In the λ sweep (seed 0) every variant ends below ERM, the consistency weight has almost no effect, and the ablation without the consistency term (λ = 0) behaves the same. Over three seeds the mean trap-test AUC is 0.555 ± 0.013 for my method and 0.540 ± 0.018 for ERM; the paired difference ranges from -0.021 to +0.033 between seeds, changing sign, and ERM alone varies between 0.528 and 0.561 with the seed. The seed matters more than the method. All models stay close to chance on the reversed test, far below their validation AUC of about 0.95.

Why does the idea fail here? Four explanations are compatible with the data; the experiments above separate some of them.

1. **Synthetic and real artifacts are different features.** The consistency loss teaches the network to ignore *my* rulers, bubbles and vignettes. If it can tell them apart from the real ones (sharper ticks, uniform colours, perfect circles), it can learn "synthetic ruler → ignore" while keeping "real ruler → melanoma". The sensitivity test speaks against the simple form of this explanation: ERM responds to my synthetic rulers, dark corners and hair exactly in the direction of its training bias, so the synthetic artifacts activate the learned shortcut, and my model no longer responds to them. Yet the trap-test AUC rises by only 0.014 on average. Invariance to these artifact features is learned, but it is not what limits performance on the trap test.
2. **The real artifact is never removed.** A counterfactual pair always contains the original image with its real artifacts in *both* views. Adding a ruler to a benign image does create a "ruler without melanoma" example, but the real rulers in the training set stay perfectly predictive at bias 1, and the objective never asks the model to be invariant to them. Removing artifacts (inpainting) instead of adding them would attack the shortcut directly; it is harder to do convincingly and is the natural next step.
3. **The shortcut is not only the six artifact types.** The bias of the trap sets is defined through inferred artifact labels, and artifacts are tied to the archive an image comes from (BCN20000, HAM10000, MSK), which also differs in colour, resolution and framing. The image-source analysis supports this explanation: resampling by artifacts reverses the archive–melanoma association as well (archive alone ranks the test images with AUC 0.42), the models' predictions follow the training melanoma rate of each archive, and inside the single archive where this cue is constant (HAM) they rank clearly better than overall. Artifact synthesis cannot touch this cue.
4. **Model selection rewards the shortcut.** The validation part carries the training bias, so the selected checkpoint is the one that uses the shortcut best. All variants with synthetic artifacts reach a slightly *higher* validation AUC than ERM, which suggests they still fit the shortcut. This protocol is the one of [2] and is what a practitioner without a debiased validation set would do, so I kept it.

**The lesion leakage matters for in-distribution numbers, not for the main conclusion.** About 42–49 % of the trap test images share a lesion with a training image. On the lesion-grouped split, where the overlap is removed, both ERM and my method fall below chance (0.465 and 0.456, one seed), so the overlap probably makes the published trap test look easier than it is. The comparison between the methods does not change.

**Cost.** Consistency training needs two forward passes per image and synthesises artifacts on the CPU; on a Kaggle T4 with 4 vCPUs it is 2.7× slower than ERM per epoch (145 s vs 54 s) and uses twice the GPU memory. Because it does not improve robustness, the extra cost buys nothing in this setting.

# 7 Limitations

* **One split, short training.** All results use trap split 1 of 10 and 8 epochs; only the main comparison has three seeds. The trap sets have 10 splits per bias level, and the bootstrap intervals only cover test-set sampling, not the split.
* **Inferred artifact labels.** Subgroups and the domains of EPVT use the automatically inferred labels of [2], binarised at 0.6; they contain errors, especially for rare types (ink, patches).
* **EPVT is not fully compared.** The released EPVT code runs only after several fixes and did not fit a T4 at its default batch size; I report only whether a short run works, not a trained EPVT model. The comparison with EPVT asked by the research question is therefore still open.
* **Only ResNet-50.** ViT-B/16 was only timed (130 s per epoch); EPVT uses ViT-B/16, so a fair comparison with it needs ViT runs for ERM and for my method.
* **No external test sets.** Derm7pt and PH2 require registration; their access requests are pending, so out-of-distribution transfer was not measured.
* **Held-out artifact types** (synthesising five types and testing on the sixth) were planned but not run.

# 8 Conclusion

I built a procedural synthesiser for six dermoscopic artifact types and trained ResNet-50 melanoma classifiers to be invariant to synthetic artifact counterfactuals. The method does what it is trained to do: the models stop reacting to synthetic artifacts, whereas ERM shifts its melanoma probability by about 0.3 for an added ruler or dark corner. On the artifact trap sets of Bissoto et al. this buys little: over three seeds the trap-test AUC rises from 0.540 to 0.555 on average, the sign of the paired difference depends on the seed, and all models stay close to chance. Along the way I found that 42–49 % of the trap test images share a lesion with training images and released lesion-grouped splits, and I measured how strongly the models react to each synthetic artifact. My reading of the results is that invariance to *added* synthetic artifacts is not enough to undo a shortcut learned from real data; the next experiments are artifact removal by inpainting, a debiased validation set for model selection, EPVT and ERM on ViT-B/16, the remaining nine splits, and Derm7pt/PH2 once access is granted.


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
