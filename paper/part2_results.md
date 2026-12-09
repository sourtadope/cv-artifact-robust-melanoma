# 5 Results

## 5.1 The shortcut is reproduced

Trained on the unbiased split (bias 0), ERM reaches a validation AUC of 0.914 and a test AUC of 0.906. Trained at bias 1, it looks even better on validation (0.949) but falls to **0.561** on the test part, where the artifact–label correlation is reversed — close to chance. Validation performance under the training bias says nothing about robustness, which is the failure this project targets.

## 5.2 Artifact-counterfactual training vs ERM

*3-seed runs in progress — single-seed results below.*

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

## 5.5 Lesion-grouped splits

After regrouping, no test image shares a lesion with training (0 % in all 60 splits); on average 3473 images change part. The bias survives but is weaker: at bias 1 the ruler correlation is +0.41 in training and -0.24 in test (original +0.49 / -0.39), dark corners +0.38 / -0.29 (original +0.43 / -0.46).

| Method (grouped split 1, bias 1, seed 0) | Validation AUC | Trap-test AUC |
|---|---|---|
| ERM | 0.930 | **0.465** |
| Consistency, λ = 1 (mine) | 0.935 | **0.456** |

: Lesion-grouped split.

GROUPED_TEXT
## 5.6 Cost

| Run (Kaggle T4) | seconds / epoch | images / s | GPU memory |
|---|---|---|---|
| ResNet-50 ERM | 54 | 228 | 3.3 GB |
| ResNet-50 consistency (two views) | 145 | 85 (× 2) | 6.2 GB |
| ViT-B/16 ERM | 130 | 95 | 6.2 GB |

: Training cost. Consistency training is limited by artifact synthesis on 4 vCPUs, not by the GPU.

EPVT_TEXT