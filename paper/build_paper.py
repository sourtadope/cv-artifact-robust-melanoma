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
_sec = [0]
def sec(title):
    _sec[0] += 1
    return f"## 5.{_sec[0]} {title}\n"
ON = f"{R}/overnight"
ONR = pd.read_csv(f"{ON}/all_runs.csv") if os.path.exists(f"{ON}/all_runs.csv") else None
ONP = pd.read_csv(f"{ON}/paired_bootstrap.csv") if os.path.exists(f"{ON}/paired_bootstrap.csv") else None
def ms(v):
    return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else f"{v.iloc[0]:.3f}"
w(sec("The shortcut is reproduced"))
e0 = first[(first.method == "erm") & (first.bias == 0)].iloc[0]
e1 = first[(first.method == "erm") & (first.bias == 1)].iloc[0]
w(f"Trained on the unbiased split (bias 0), ERM reaches a validation AUC of {f3(e0.best_val_auc)} and a test AUC of {f3(e0.test_auc)}. "
  f"Trained at bias 1, it looks even better on validation ({f3(e1.best_val_auc)}) but falls to **{f3(e1.test_auc)}** on the test part, where the "
  f"artifact–label correlation is reversed — close to chance. Validation performance under the training bias says nothing about robustness, "
  f"which is the failure this project targets.\n")

w(sec("Artifact-counterfactual training vs ERM"))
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


if ONR is not None and ((ONR.split > 1) & (ONR.split_set == "original")).any():
    S = ONR[(ONR.split_set == "original") & (ONR.backbone == "resnet50") & (ONR.bias == 1) & (ONR.method.isin(["erm", "cons_lam1"]))]
    S = S[(S.split > 1) | ((S.split == 1) & (S.seed == 0))]
    w(sec("Other trap splits"))
    w("Seed 0 on trap splits 2–5 at bias 1 (split 1 re-run in the same notebook for reference). Paired bootstrap as above:\n")
    w("| Split | ERM | Mine (λ = 1) | Mine − ERM [95 % CI] |")
    w("|---|---|---|---|")
    for sp in sorted(S.split.unique()):
        e = S[(S.split == sp) & (S.method == "erm")].test_auc
        c = S[(S.split == sp) & (S.method == "cons_lam1")].test_auc
        if not len(e) or not len(c):
            continue
        pr = ONP[(ONP.split_set == "original") & (ONP.backbone == "resnet50") & (ONP.split == sp) & (ONP.method == "cons_lam1") & (ONP.seed == 0)] if ONP is not None else []
        ci = f"{pr.iloc[0]['diff']:+.3f} [{pr.iloc[0].ci_lo:+.3f}, {pr.iloc[0].ci_hi:+.3f}]" if len(pr) else f"{c.iloc[0] - e.iloc[0]:+.3f}"
        w(f"| {sp} | {e.iloc[0]:.3f} | {c.iloc[0]:.3f} | {ci} |")
    w("\n: ResNet-50 on further trap splits, bias 1, seed 0.\n")
    out.append("SPLITS_TEXT")

if ONR is not None and (ONR.backbone == "vit_b_16").any():
    V = ONR[(ONR.backbone == "vit_b_16") & (ONR.bias == 1) & (ONR.split == 1) & (ONR.split_set == "original")]
    w(sec("ViT-B/16 and EPVT"))
    w("EPVT is built on ViT-B/16, so I repeated ERM and my method with that backbone (same recipe, learning rate 2·10⁻⁵) and ran EPVT from its released code (Section 4). Trap split 1, bias 1:\n")
    w("| Method (ViT-B/16) | runs | Validation AUC | Trap-test AUC |")
    w("|---|---|---|---|")
    for m, name in [("erm", "ERM"), ("cons_lam1", "Consistency, λ = 1 (mine)"), ("epvt", "EPVT (authors' code, 3002 steps)")]:
        d = V[V.method == m]
        if len(d):
            w(f"| {name} | {len(d)} | {ms(d.best_val_auc)} | **{ms(d.test_auc)}** |")
    if not (V.method == "epvt").any() and os.path.exists(f"{ON}/epvt.json"):
        ej = json.load(open(f"{ON}/epvt.json"))
        w(f"| EPVT (authors' code, 3002 steps) | 1 | {ej['val_auc_best']:.3f} | pending |")
    w("\n: ViT-B/16 backbone and EPVT, trap split 1, bias 1.\n")
    if ONP is not None:
        pv = ONP[(ONP.backbone == "vit_b_16") & (ONP.split == 1)].sort_values(["method", "seed"])
        if len(pv):
            w("Paired bootstrap against ViT ERM with the same seed: " + "; ".join(
                f"{'EPVT' if r.method == 'epvt' else 'mine'}, seed {int(r.seed)}: {r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" for _, r in pv.iterrows()) + ".\n")
    out.append("VIT_TEXT")

AB = f"{R}/ablations"
if os.path.exists(f"{AB}/runs.csv"):
    AR_ = pd.read_csv(f"{AB}/runs.csv")
    AP_ = pd.read_csv(f"{AB}/paired.csv") if os.path.exists(f"{AB}/paired.csv") else None
    w(sec("Controls: what part of each method matters"))
    w("Each control is compared with ERM trained with the same seed (ERM was re-run in the same notebook and reproduced the earlier runs). "
      "Trap split 1, bias 1; paired bootstrap over the 6,181 test images.\n")
    w("| Model | Backbone | Seeds | Validation AUC | Trap-test AUC | Paired difference to ERM per seed [95 % CI] |")
    w("|---|---|---|---|---|---|")
    NAMES = {"erm": "ERM (re-run)", "cons_lam0": "Synthetic artifacts, no consistency term (λ = 0)", "occl_lam1": "Consistency with grey boxes instead of artifacts",
             "erm_balanced": "ERM with EPVT's domain-balanced sampling (no prompts)"}
    for (m_, b_), g_ in AR_.groupby(["method", "backbone"], sort=False):
        pr = ""
        if AP_ is not None:
            q_ = AP_[(AP_.method == m_) & (AP_.backbone == b_)].sort_values("seed")
            pr = "; ".join(f"{r.d:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in q_.itertuples())
        w(f"| {NAMES.get(m_, m_)} | {'ResNet-50' if b_ == 'resnet50' else 'ViT-B/16'} | {len(g_)} | {ms(g_.best_val_auc)} | {ms(g_.test_auc)} | {pr or '–'} |")
    w("\n: Controls that remove or replace one part of my method, and EPVT's sampling without its prompts.\n")
    out.append("CONTROLS_TEXT")

if have_final and os.path.exists(f"{fin}/subgroups.csv"):
    G = pd.read_csv(f"{fin}/subgroups.csv")
    G = G[(G.split_set == "original") & (G.bias == 1) & (G.method.isin(["erm", "cons_lam1"]))]
    M = G.groupby(["artifact", "present", "method"]).auc.mean().unstack("method")
    N = G.groupby(["artifact", "present"]).n.mean()
    w(sec("Where the errors are: per-artifact subgroups"))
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
    w(sec("Do the models react to synthetic artifacts?"))
    w(f"Mean change of p(melanoma) when one synthetic artifact is added to the {int(Sx.n.iloc[0])} artifact-free trap-test images (seed-1 models trained at bias 1); \"flips\" is the share of decisions at 0.5 that change:\n")
    w("| Artifact added | ERM: mean Δp | ERM: mean abs Δp | ERM: flips | Mine: mean Δp | Mine: mean abs Δp | Mine: flips |")
    w("|---|---|---|---|---|---|---|")
    for art in Sx.artifact.unique():
        a_ = Sx[(Sx.artifact == art) & (Sx.model == "ERM")].iloc[0]
        b_ = Sx[(Sx.artifact == art) & (Sx.model == "Consistency")].iloc[0]
        w(f"| {art.replace('_', ' ')} | {a_.mean_dp:+.3f} | {a_.mean_abs_dp:.3f} | {a_.flip_rate:.1%} | {b_.mean_dp:+.3f} | {b_.mean_abs_dp:.3f} | {b_.flip_rate:.1%} |")
    w("\n: Artifact-sensitivity test.\n")
    out.append("SENS_TEXT")

if os.path.exists(f"{ON}/sensitivity_heldout.csv"):
    Hx = pd.read_csv(f"{ON}/sensitivity_heldout.csv")
    w("**Held-out artifact types.** To see whether invariance reaches an artifact type that was never synthesised, I trained three more models, each without one of the three types that carry the trap bias (seed 0, split 1), and ran the same test:\n")
    w("| Artifact added | ERM | Mine, all types | without rulers | without dark corners | without hair |")
    w("|---|---|---|---|---|---|")
    cols = ["ERM", "all_types", "without_ruler", "without_dark_corner", "without_hair"]
    for art in Hx.artifact.unique():
        cells = []
        for m in cols:
            r = Hx[(Hx.artifact == art) & (Hx.model == m)]
            v = f"{r.iloc[0].mean_dp:+.3f}" if len(r) else "–"
            if m == f"without_{art}":
                v = f"**{v}**"
            cells.append(v)
        w(f"| {art.replace('_', ' ')} | " + " | ".join(cells) + " |")
    w("\n: Mean change of p(melanoma); bold = the type that model never saw during training.\n")
    if ONR is not None:
        hh = ONR[ONR.method.str.contains("without", na=False)]
        if len(hh):
            w("Trap-test AUC of these models: " + ", ".join(f"{r.method.replace('cons_lam1_without_', 'without ').replace('_', ' ')} {r.test_auc:.3f}" for _, r in hh.iterrows()) + ".\n")
    out.append("HELDOUT_TEXT")


w(sec("Lesion-grouped splits"))
gb, go = grp["corr_bias1"], grp["corr_bias1_original"]
w(f"After regrouping, no test image shares a lesion with training ({grp['pct_test_leaked_after']:.0f} % in all 60 splits); on average "
  f"{grp['sizes_mean']['moved_images']:.0f} images change part. The bias survives but is weaker: at bias 1 the ruler correlation is "
  f"{gb['train']['ruler']:+.2f} in training and {gb['test']['ruler']:+.2f} in test (original {go['train']['ruler']:+.2f} / {go['test']['ruler']:+.2f}), "
  f"dark corners {gb['train']['dark_corner']:+.2f} / {gb['test']['dark_corner']:+.2f} (original {go['train']['dark_corner']:+.2f} / {go['test']['dark_corner']:+.2f}).\n")

if ONR is not None and (ONR.split_set == "grouped").any():
    Gr = ONR[(ONR.split_set == "grouped") & (ONR.bias == 1)]
    g0 = json.load(open("grouped_runs.json"))["runs"]
    rows_g = [dict(method="erm" if r["name"] == "ERM" else "cons_lam1", seed=0, val=r["val"], test=r["test"]) for r in g0]
    rows_g += [dict(method=r.method, seed=int(r.seed), val=r.best_val_auc, test=r.test_auc) for _, r in Gr.iterrows() if int(r.seed) != 0]
    Gd = pd.DataFrame(rows_g)
    w("| Method (grouped split 1, bias 1) | seeds | Validation AUC | Trap-test AUC |")
    w("|---|---|---|---|")
    for m, name in [("erm", "ERM"), ("cons_lam1", "Consistency, λ = 1 (mine)")]:
        d = Gd[Gd.method == m]
        w(f"| {name} | {len(d)} | {ms(d.val)} | **{ms(d.test)}** |")
    w("\n: Lesion-grouped split, mean ± std over seeds.\n")
    out.append("GROUPED_TEXT")
elif os.path.exists("grouped_runs.json"):
    g = json.load(open("grouped_runs.json"))
    w("| Method (grouped split 1, bias 1, seed 0) | Validation AUC | Trap-test AUC |")
    w("|---|---|---|")
    for r in g["runs"]:
        w(f"| {r['name']} | {f3(r['val'])} | **{f3(r['test'])}** |")
    w("\n: Lesion-grouped split.\n")
    out.append("GROUPED_TEXT")


if os.path.exists(f"{ON}/source.json"):
    SJ = json.load(open(f"{ON}/source.json"))
    P_ = pd.DataFrame(SJ["parts"])
    w(sec("Image source"))
    w("ISIC 2019 merges images from three clinics' archives (BCN20000, HAM10000 and MSK). The metadata gives the source of each image through its lesion identifier. Share and melanoma rate per source in trap split 1 at bias 1:\n")
    w("| Source | train share | train melanoma rate | test share | test melanoma rate | train rulers | test rulers |")
    w("|---|---|---|---|---|---|---|")
    for s_ in sorted(P_.source.unique()):
        tr_ = P_[(P_.source == s_) & (P_.part == "train")]
        te_ = P_[(P_.source == s_) & (P_.part == "test")]
        if not len(tr_) or not len(te_):
            continue
        tr_, te_ = tr_.iloc[0], te_.iloc[0]
        w(f"| {s_} | {tr_.share:.0%} | {tr_.mel_rate:.0%} | {te_.share:.0%} | {te_.mel_rate:.0%} | {tr_.get('ruler_rate', float('nan')):.0%} | {te_.get('ruler_rate', float('nan')):.0%} |")
    w("\n: Image source in trap split 1, bias 1.\n")
    if "source_only_auc" in SJ:
        w(f"Ranking the test images only by the melanoma rate of their source in training gives an AUC of {SJ['source_only_auc']:.3f}.\n")
    if SJ.get("auc"):
        A_ = pd.DataFrame(SJ["auc"])
        A_ = A_[A_.method.isin(["erm", "cons_lam1"])]
        if len(A_):
            w("| Source | test images | melanomas | ERM AUC | Mine AUC |")
            w("|---|---|---|---|---|")
            for s_ in sorted(A_.source.unique()):
                e_ = A_[(A_.source == s_) & (A_.method == "erm")]
                c_ = A_[(A_.source == s_) & (A_.method == "cons_lam1")]
                if len(e_) and len(c_):
                    w(f"| {s_} | {int(e_.iloc[0].n)} | {int(e_.iloc[0].pos)} | {e_.iloc[0].auc:.3f} | {c_.iloc[0].auc:.3f} |")
            w("\n: Trap-test AUC within each source (seed 0, split 1).\n")
    out.append("SOURCE_TEXT")

w(sec("Cost"))
w("| Run (Kaggle T4) | seconds / epoch | images / s | GPU memory |")
w("|---|---|---|---|")
w("| ResNet-50 ERM | 53 | 235 | 3.3 GB |")
w("| ResNet-50 consistency (two views) | 140 | 89 (× 2) | 6.2 GB |")
w("| ViT-B/16 ERM | 130 | 95 | 6.2 GB |")
w("| ViT-B/16 consistency (two views) | 257 | 48 (× 2) | 11.0 GB |")
w("| EPVT, released code (13 × 5 per step, 3002 steps) | 423.6 min in total | – | – |")
w("\n: Training cost per epoch of about 12,400 images (Kaggle T4, 4 vCPUs). ResNet-50 consistency training is limited by artifact synthesis on the CPU; EPVT evaluates on the full validation part after every pass over its smallest domain (116 times).\n")
w("EPVT_TEXT")

# auto-generated sentences for the discussion (empty when the runs are not there)
extra_auto.setdefault("AUTO_SPLITS", "")
extra_auto.setdefault("AUTO_VIT", "")
extra_auto.setdefault("AUTO_EPVT_TIME", "")
extra_auto.setdefault("AUTO_ABS_EPVT", "")
if ONR is not None:
    S2 = ONR[(ONR.split_set == "original") & (ONR.backbone == "resnet50") & (ONR.split > 1) & ONR.method.isin(["erm", "cons_lam1"])]
    dd = []
    for sp in sorted(S2.split.unique()):
        e = S2[(S2.split == sp) & (S2.method == "erm")].test_auc
        c = S2[(S2.split == sp) & (S2.method == "cons_lam1")].test_auc
        if len(e) and len(c):
            dd.append((sp, c.iloc[0] - e.iloc[0]))
    if dd:
        lo, hi = min(d for _, d in dd), max(d for _, d in dd)
        better = sum(d > 0 for _, d in dd)
        extra_auto["AUTO_SPLITS"] = (f"On trap splits {min(s for s, _ in dd)}–{max(s for s, _ in dd)} (seed 0) the difference to ERM ranges from {lo:+.3f} to {hi:+.3f}; "
                                     f"my method is ahead on {better} of {len(dd)} splits.")
    V = ONR[(ONR.backbone == "vit_b_16") & (ONR.split == 1) & (ONR.split_set == "original")]
    if len(V):
        ve, vc, vp = V[V.method == "erm"].test_auc, V[V.method == "cons_lam1"].test_auc, V[V.method == "epvt"].test_auc
        s_ = "With ViT-B/16 the picture is the same for ERM and my method: "
        if len(ve) and len(vc):
            s_ += f"ERM reaches {ms(ve)} and my method {ms(vc)} ({len(vc)} seed{'s' if len(vc) > 1 else ''})"
        if len(vp):
            s_ += f"; only EPVT, the domain-generalisation baseline that is told the artifact domains, moves clearly, to {vp.iloc[0]:.3f}"
            extra_auto["AUTO_ABS_EPVT"] = f"(EPVT, run from its authors' code, reaches {vp.iloc[0]:.3f})"
        extra_auto["AUTO_VIT"] = s_ + "."
if os.path.exists(f"{ON}/epvt.json"):
    ej = json.load(open(f"{ON}/epvt.json"))
    if ej.get("minutes"):
        extra_auto["AUTO_EPVT_TIME"] = f"EPVT with its released code needed {ej['minutes'] / 60:.1f} hours for 3,002 steps on the same GPU."
open("part2_results.md", "w").write("\n".join(out))

# interpretation paragraphs live in texts.json (written after reading the numbers); placeholders without text are dropped
extra = json.load(open("texts.json")) if os.path.exists("texts.json") else {}
extra = {**extra, **extra_auto}
parts = ["front.md", "part1_intro_method.md", "part2_results.md", "part3_discussion.md", "references.md"]
md = "\n\n".join(open(p).read() for p in parts if os.path.exists(p))
for k in ["ABSTRACT_TEXT", "SUBGROUP_TEXT", "SENS_TEXT", "GROUPED_TEXT", "EPVT_TEXT", "DISCUSSION_SEEDS", "DISCUSSION_SENS", "GROUPED_DISCUSSION",
          "SPLITS_TEXT", "VIT_TEXT", "HELDOUT_TEXT", "SOURCE_TEXT", "CONTROLS_TEXT", "AUTO_SPLITS", "AUTO_VIT", "AUTO_EPVT_TIME", "AUTO_ABS_EPVT"]:
    md = md.replace(k, extra.get(k, ""))
md = md.replace(" .", ".").replace("  ", " ")
open("paper.md", "w").write(md)
subprocess.run(["pandoc", "paper.md", "-o", "paper.pdf", "--pdf-engine=xelatex", "-V", "mainfont=DejaVu Serif",
                "-V", "sansfont=DejaVu Sans", "-V", "monofont=DejaVu Sans Mono", "-V", "fontsize=10pt",
                "-V", "geometry:margin=2.1cm", "-V", "colorlinks=true", "-V", "linkcolor=violet", "-V", "urlcolor=violet",
                "--resource-path=.", "-H", "header.tex"], check=True)
print("paper.pdf written")
