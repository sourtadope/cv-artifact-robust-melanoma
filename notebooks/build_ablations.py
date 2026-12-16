"""Builds notebooks 12 (grey-occlusion control, EPVT-style balanced sampling with ViT-B/16) and
13 (λ = 0 and balanced sampling with ResNet-50, three seeds). ERM is re-run in each notebook so that
the paired bootstrap uses predictions on the same test images (ResNet-50 training is deterministic)."""
import json

from build_overnight2 import SETUP, SUMMARY, code, md, save

R = 'R = f"--data {DATA} --splits {SPLITS} --backbone resnet50 --split 1 --bias 1 --epochs 8 --batch 64 --workers 4 --eval_test --out results/abl"'
H = [
    md("""# Stage 4e — controls that isolate the proposed change (Kaggle, GPU)
**Input:** output of `notebook-1a`. Trap split 1, bias 1.

1. **Ablation (b), grey occlusion:** the same consistency training (λ = 1), but the six artifact types are replaced by grey rectangles
   outside the lesion. If this works as well as the artifacts, the artifacts themselves are not what matters. ResNet-50, seeds 0–2, with ERM re-run as the paired reference.
2. **EPVT's sampling without EPVT's prompts:** ViT-B/16 ERM where every batch holds 13 images from each of EPVT's five artifact domains
   (`--balance`, batch 65 = 13 × 5 as in my EPVT run), against ViT-B/16 ERM, seed 0. Separates the two parts of EPVT."""),
    code(SETUP),
    code(R + '''
for seed in [0, 1, 2]:
    !python src/train_erm.py {R} --seed {seed} --method erm
    !python src/train_erm.py {R} --seed {seed} --method consistency --lam 1 --types occlusion'''),
    code('''VIT = f"--data {DATA} --splits {SPLITS} --backbone vit_b_16 --split 1 --bias 1 --epochs 8 --workers 4 --eval_test --out results/abl"
!python src/train_erm.py {VIT} --seed 0 --batch 64 --method erm
!python src/train_erm.py {VIT} --seed 0 --batch 65 --method erm --balance'''),
    code(SUMMARY.replace("{OUT}", "results/summary_h")),
    code('!find results -name "best.pt" -delete; rm -rf /kaggle/working/repo/external; ls -R results | head -40'),
]
save(H, "notebooks/12_occlusion_balanced_vit_kaggle.ipynb")
I = [
    md("""# Stage 4f — λ = 0 and EPVT-style balanced sampling, ResNet-50, three seeds (Kaggle, GPU)
**Input:** output of `notebook-1a`. Trap split 1, bias 1, seeds 0–2.

1. **Ablation (a), λ = 0:** synthetic artifacts as plain augmentation, no consistency term. Seed 0 was run before (0.535); seeds 1–2 are new.
2. **Balanced sampling** (`--balance`, 13 images per artifact domain per batch) with ResNet-50 ERM.
ERM is re-run here as the paired reference (deterministic, identical to the earlier runs)."""),
    code(SETUP),
    code(R + '''
RB = R.replace("--batch 64", "--batch 65")
for seed in [0, 1, 2]:
    !python src/train_erm.py {R} --seed {seed} --method erm
    !python src/train_erm.py {RB} --seed {seed} --method erm --balance
    !python src/train_erm.py {R} --seed {seed} --method consistency --lam 0'''),
    code(SUMMARY.replace("{OUT}", "results/summary_i")),
    code('!find results -name "best.pt" -delete; rm -rf /kaggle/working/repo/external; ls -R results | head -40'),
]
save(I, "notebooks/13_lam0_balanced_resnet_kaggle.ipynb")
print("ok")
