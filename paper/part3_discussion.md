# 6 Discussion

**The answer to the research question is mostly no.** On the trap sets, training with synthetic artifact counterfactuals and a consistency loss did not reliably reduce the reliance on real artifacts. In the λ sweep (seed 0) every variant ends below ERM, the consistency weight has almost no effect, and the ablation without the consistency term (λ = 0) behaves the same. DISCUSSION_SEEDS All models stay close to chance on the reversed test, far below their validation AUC of about 0.95.

Why does the idea fail here? Four explanations are compatible with the data; the experiments above separate some of them.

1. **Synthetic and real artifacts are different features.** The consistency loss teaches the network to ignore *my* rulers, bubbles and vignettes. If it can tell them apart from the real ones (sharper ticks, uniform colours, perfect circles), it can learn "synthetic ruler → ignore" while keeping "real ruler → melanoma". DISCUSSION_SENS
2. **The real artifact is never removed.** A counterfactual pair always contains the original image with its real artifacts in *both* views. Adding a ruler to a benign image does create a "ruler without melanoma" example, but the real rulers in the training set stay perfectly predictive at bias 1, and the objective never asks the model to be invariant to them. Removing artifacts (inpainting) instead of adding them would attack the shortcut directly; it is harder to do convincingly and is the natural next step.
3. **The shortcut is not only the six artifact types.** The bias of the trap sets is defined through inferred artifact labels, and these correlate with the image source (BCN20000, HAM10000, MSK), which also differs in colour, resolution and framing. A model can exploit source style that no artifact synthesiser touches. This is a hypothesis; I have not tested it.
4. **Model selection rewards the shortcut.** The validation part carries the training bias, so the selected checkpoint is the one that uses the shortcut best. All variants with synthetic artifacts reach a slightly *higher* validation AUC than ERM, which suggests they still fit the shortcut. This protocol is the one of [2] and is what a practitioner without a debiased validation set would do, so I kept it.

**The lesion leakage matters for in-distribution numbers, not for the main conclusion.** About 42–49 % of the trap test images share a lesion with a training image. GROUPED_DISCUSSION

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

# AI-assistance disclosure

This project was carried out with substantial help from an AI assistant (Claude, Anthropic). The assistant wrote most of the code in the repository, prepared and launched the Kaggle notebooks, and drafted this report and the project website from the result files. I chose the topic and the research question, and I am responsible for the content. All numbers come from the logged outputs of the Kaggle runs and of the check scripts in the repository; the result tables are generated by `paper/build_paper.py` from the files in `results/`.
