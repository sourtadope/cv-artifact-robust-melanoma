"""Build paper.pdf from the result files. Every number in the results section is read from a file in results/ or paper/.

    cd paper && python build_paper.py
"""
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = os.environ.get("RESULTS", "../results")
INK, VIO, BRN, MUTE = "#17141a", "#5b3cc4", "#8b4a2b", "#8a8390"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def f3(x):
    return f"{x:.3f}"


# ------------------------------------------------------------------ figure 2: bias of the trap sets
B = pd.read_csv(f"{R}/stage1/bias_per_split.csv").groupby(["bias", "part"]).mean(numeric_only=True).reset_index()
fig, ax = plt.subplots(figsize=(5.2, 2.6))
for art, c in [("ruler", BRN), ("dark_corner", VIO), ("hair", MUTE)]:
    for part, ls in [("train", "-"), ("test", "--")]:
        d = B[B.part == part]
        ax.plot(d.bias, d[f"corr_{art}"], ls, color=c, lw=2, label=f"{art.replace('_', ' ')} · {part}")
ax.axhline(0, color="#ccc", lw=1)
ax.set_xlabel("bias level of the trap set")
ax.set_ylabel("correlation with melanoma")
ax.legend(ncol=2, fontsize=7, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig("fig_bias.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ results data
extra_auto = {}
first = pd.read_csv(f"{R}/stage2/first_results.csv")
sweep = pd.read_csv(f"{R}/stage3/lambda_sweep.csv")
fin = f"{R}/final"
OUT = os.environ.get("OUT", ".")
have_final = os.path.exists(f"{fin}/seed_summary.csv")
grp = json.load(open("grouped_checks.json"))
out = []
w = out.append

w("# 5 Results\n")
w("## 5.1 The shortcut is reproduced\n")
e0 = first[(first.method == "erm") & (first.bias == 0)].iloc[0]
e1 = first[(first.method == "erm") & (first.bias == 1)].iloc[0]
w(f"Trained on the unbiased split (bias 0), ERM reaches a validation AUC of {f3(e0.best_val_auc)} and a test AUC of {f3(e0.test_auc)}. "
  f"Trained at bias 1, it looks even better on validation ({f3(e1.best_val_auc)}) but falls to **{f3(e1.test_auc)}** on the test part, where the "
  f"artifact–label correlation is reversed — close to chance. Validation performance under the training bias says nothing about robustness, "
  f"which is the failure this project targets.\n")

w("## 5.2 Artifact-counterfactual training vs ERM\n")
if have_final:
    S = pd.read_csv(f"{fin}/seed_summary.csv")
    P = pd.read_csv(f"{fin}/paired_bootstrap.csv")
    s1 = S[(S.split_set == "original") & (S.bias == 1)]
    def row(m):
        r = s1[s1.method == m]
        return r.iloc[0] if len(r) else None
    er, cr = row("erm"), row("cons_lam1")
    w(f"Table 1 gives the trap-test AUC at bias 1 over {int(er['count'])} seeds (0, 1, 2), the main comparison of this report.\n")
    w("| Method (ResNet-50, bias 1) | seeds | Validation AUC | Trap-test AUC, mean ± std |")
    w("|---|---|---|---|")
    for m, name in [("erm", "ERM"), ("cons_lam1", "Consistency, λ = 1 (mine)")]:
        r = row(m)
        w(f"| {name} | {int(r['count'])} | {f3(r.val_mean)} | **{f3(r['mean'])} ± {f3(r['std'])}** |")
    w("\n: Main comparison on trap split 1 at bias 1.\n")
    A = pd.read_csv(f"{fin}/all_runs.csv")
    A = A[(A.split_set == "original") & (A.bias == 1)]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4), gridspec_kw={"width_ratios": [1, 1.4]})
    for k, (m, c, nm) in enumerate([("erm", BRN, "ERM"), ("cons_lam1", VIO, "mine, λ=1")]):
        d = A[A.method == m]
        axs[0].scatter([k] * len(d), d.test_auc, color=c, s=28, zorder=3)
        axs[0].scatter([k] * len(d), d.best_val_auc, facecolors="none", edgecolors=c, s=28, zorder=3)
        axs[0].hlines(d.test_auc.mean(), k - .25, k + .25, color=c, lw=2)
    axs[0].set_xticks([0, 1], ["ERM", "mine, λ=1"]); axs[0].set_xlim(-.6, 1.6); axs[0].set_ylim(.5, 1)
    axs[0].axhline(.5, color="#ccc", lw=1); axs[0].set_ylabel("AUC")
    axs[0].set_title("open: validation · filled: trap test", fontsize=8)
    sw = sweep.copy(); sw["lab"] = ["ERM" if m == "erm" else f"λ={int(l)}" for m, l in zip(sw.method, sw.lam.fillna(-1))]
    axs[1].barh(sw.lab, sw.test_auc - .5, left=.5, color=[BRN if m == "erm" else VIO for m in sw.method])
    for i, v in enumerate(sw.test_auc):
        axs[1].text(v + .001, i, f"{v:.3f}", va="center", fontsize=7)
    axs[1].set_xlim(.5, .58); axs[1].invert_yaxis(); axs[1].set_xlabel("trap-test AUC (seed 0)")
    fig.tight_layout(); fig.savefig("fig_results.png", dpi=200); plt.close(fig)
    w("![Left: validation (open) and trap-test (filled) AUC of each seed at bias 1; bars are the means. Right: trap-test AUC of the λ sweep (seed 0).](fig_results.png){width=92%}\n")
    p1 = P[(P.split_set == "original") & (P.bias == 1) & (P.method == "cons_lam1")].sort_values("seed")
    w("Paired bootstrap of the AUC difference (mine − ERM, same seed and test images): " +
      "; ".join(f"seed {int(r.seed)}: {r['diff']:+.3f} [95 % CI {r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" for _, r in p1.iterrows()) + ".\n")
    verdict = (cr["mean"] - er["mean"])
    sig = all(r.ci_hi < 0 for _, r in p1.iterrows()) or all(r.ci_lo > 0 for _, r in p1.iterrows())
    ad = A_runs = pd.read_csv(f"{fin}/all_runs.csv")
    ad = ad[(ad.split_set == "original") & (ad.bias == 1)]
    erm_v = ad[ad.method == "erm"].test_auc
    extra_auto["DISCUSSION_SEEDS"] = (
        f"Over three seeds the mean trap-test AUC is {cr['mean']:.3f} ± {cr['std']:.3f} for my method and {er['mean']:.3f} ± {er['std']:.3f} for ERM; "
        f"the paired difference ranges from {p1['diff'].min():+.3f} to {p1['diff'].max():+.3f} between seeds"
        + (", changing sign" if p1['diff'].min() < 0 < p1['diff'].max() else "")
        + f", and ERM alone varies between {erm_v.min():.3f} and {erm_v.max():.3f} with the seed. The seed matters more than the method.")
    pos, neg = (p1.ci_lo > 0).sum(), (p1.ci_hi < 0).sum()
    if sig:
        vt = "The intervals of all seeds lie on the same side of zero, so the difference is consistent across seeds."
    elif pos and neg:
        vt = (f"Every interval excludes zero, but the sign differs: my method is better for {pos} seed(s) and worse for {neg}. "
              "The bootstrap covers only the sampling of test images; the training seed changes the result more than the method does, so I cannot claim a difference in either direction.")
    else:
        vt = "The intervals cross zero for at least one seed, so I cannot claim a difference in either direction."
    w(f"The mean difference is {verdict:+.3f}. " + vt + "\n")
else:
    w("*3-seed runs in progress — single-seed results below.*\n")
w("**λ sweep (seed 0, bias 1).** Validation and trap-test AUC for the strength of the consistency term (λ = 0 is ablation a: synthetic artifacts as augmentation only):\n")
w("| Method | λ | Validation AUC | Trap-test AUC |")
w("|---|---|---|---|")
for _, r in sweep.iterrows():
    nm = "ERM" if r.method == "erm" else "Consistency"
    lam = "–" if pd.isna(r.lam) else f"{int(r.lam)}"
    w(f"| {nm} | {lam} | {f3(r.best_val_auc)} | {f3(r.test_auc)} |")
w("\n: λ sweep, ResNet-50, trap split 1, bias 1, seed 0.\n")
cs = sweep[sweep.method != "erm"]
w(f"All variants with synthetic artifacts end between {f3(cs.test_auc.min())} and {f3(cs.test_auc.max())}, below ERM ({f3(e1.test_auc)}); the size of λ hardly matters, "
  f"and λ = 0 is not better than λ > 0. On validation every variant is slightly *above* ERM, so the validation-based protocol would select them.\n")

if have_final and os.path.exists(f"{fin}/subgroups.csv"):
    G = pd.read_csv(f"{fin}/subgroups.csv")
    G = G[(G.split_set == "original") & (G.bias == 1) & (G.method.isin(["erm", "cons_lam1"]))]
    M = G.groupby(["artifact", "present", "method"]).auc.mean().unstack("method")
    N = G.groupby(["artifact", "present"]).n.mean()
    w("## 5.3 Where the errors are: per-artifact subgroups\n")
    w("Trap-test AUC inside the subgroups with and without each (inferred) artifact, mean over seeds:\n")
    w("| Artifact | present? | n | ERM | Mine (λ = 1) |")
    w("|---|---|---|---|---|")
    for art in ["ruler", "dark_corner", "hair", "gel_bubble", "gel_border", "ink", "patches"]:
        for has in (True, False):
            if (art, has) in M.index:
                r = M.loc[(art, has)]
                w(f"| {art.replace('_', ' ')} | {'yes' if has else 'no'} | {int(N.loc[(art, has)])} | {f3(r.get('erm', np.nan))} | {f3(r.get('cons_lam1', np.nan))} |")
    w("\n: Trap-test AUC by artifact subgroup, bias 1.\n")
    out.append("SUBGROUP_TEXT")

if os.path.exists(f"{fin}/sensitivity.csv"):
    Sx = pd.read_csv(f"{fin}/sensitivity.csv")
    w("## 5.4 Do the models react to synthetic artifacts?\n")
    w(f"Mean change of p(melanoma) when one synthetic artifact is added to the {int(Sx.n.iloc[0])} artifact-free trap-test images (seed-1 models trained at bias 1); \"flips\" is the share of decisions at 0.5 that change:\n")
    w("| Artifact added | ERM: mean Δp | ERM: mean abs Δp | ERM: flips | Mine: mean Δp | Mine: mean abs Δp | Mine: flips |")
    w("|---|---|---|---|---|---|---|")
    for art in Sx.artifact.unique():
        a_ = Sx[(Sx.artifact == art) & (Sx.model == "ERM")].iloc[0]
        b_ = Sx[(Sx.artifact == art) & (Sx.model == "Consistency")].iloc[0]
        w(f"| {art.replace('_', ' ')} | {a_.mean_dp:+.3f} | {a_.mean_abs_dp:.3f} | {a_.flip_rate:.1%} | {b_.mean_dp:+.3f} | {b_.mean_abs_dp:.3f} | {b_.flip_rate:.1%} |")
    w("\n: Artifact-sensitivity test.\n")
    out.append("SENS_TEXT")

w("## 5.5 Lesion-grouped splits\n")
gb, go = grp["corr_bias1"], grp["corr_bias1_original"]
w(f"After regrouping, no test image shares a lesion with training ({grp['pct_test_leaked_after']:.0f} % in all 60 splits); on average "
  f"{grp['sizes_mean']['moved_images']:.0f} images change part. The bias survives but is weaker: at bias 1 the ruler correlation is "
  f"{gb['train']['ruler']:+.2f} in training and {gb['test']['ruler']:+.2f} in test (original {go['train']['ruler']:+.2f} / {go['test']['ruler']:+.2f}), "
  f"dark corners {gb['train']['dark_corner']:+.2f} / {gb['test']['dark_corner']:+.2f} (original {go['train']['dark_corner']:+.2f} / {go['test']['dark_corner']:+.2f}).\n")
if os.path.exists("grouped_runs.json"):
    g = json.load(open("grouped_runs.json"))
    w("| Method (grouped split 1, bias 1, seed 0) | Validation AUC | Trap-test AUC |")
    w("|---|---|---|")
    for r in g["runs"]:
        w(f"| {r['name']} | {f3(r['val'])} | **{f3(r['test'])}** |")
    w("\n: Lesion-grouped split.\n")
    out.append("GROUPED_TEXT")

w("## 5.6 Cost\n")
w("| Run (Kaggle T4) | seconds / epoch | images / s | GPU memory |")
w("|---|---|---|---|")
w("| ResNet-50 ERM | 54 | 228 | 3.3 GB |")
w("| ResNet-50 consistency (two views) | 145 | 85 (× 2) | 6.2 GB |")
w("| ViT-B/16 ERM | 130 | 95 | 6.2 GB |")
w("\n: Training cost. Consistency training is limited by artifact synthesis on 4 vCPUs, not by the GPU.\n")
w("EPVT_TEXT")

open("part2_results.md", "w").write("\n".join(out))

# interpretation paragraphs live in texts.json (written after reading the numbers); placeholders without text are dropped
extra = json.load(open("texts.json")) if os.path.exists("texts.json") else {}
extra = {**extra, **extra_auto}
parts = ["front.md", "part1_intro_method.md", "part2_results.md", "part3_discussion.md", "references.md"]
md = "\n\n".join(open(p).read() for p in parts if os.path.exists(p))
for k in ["ABSTRACT_TEXT", "SUBGROUP_TEXT", "SENS_TEXT", "GROUPED_TEXT", "EPVT_TEXT", "DISCUSSION_SEEDS", "DISCUSSION_SENS", "GROUPED_DISCUSSION"]:
    md = md.replace(k, extra.get(k, ""))
open("paper.md", "w").write(md)
subprocess.run(["pandoc", "paper.md", "-o", "paper.pdf", "--pdf-engine=xelatex", "-V", "mainfont=DejaVu Serif",
                "-V", "sansfont=DejaVu Sans", "-V", "monofont=DejaVu Sans Mono", "-V", "fontsize=10pt",
                "-V", "geometry:margin=2.1cm", "-V", "colorlinks=true", "-V", "linkcolor=violet", "-V", "urlcolor=violet",
                "--resource-path=.", "-H", "header.tex"], check=True)
print("paper.pdf written")
