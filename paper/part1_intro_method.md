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
