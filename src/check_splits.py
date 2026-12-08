"""Stage 1 checks on the trap sets of Bissoto et al. (2022).

1. What does `label` mean?   -> compare with the ISIC 2019 ground truth (MEL, NV, BCC, ...).
2. Lesion leakage            -> does one lesion_id appear in train/val AND test of the same split?
3. Bias                      -> correlation between each artifact and the label, per bias level.
4. Coverage                  -> are all images of the splits present in the resized folder?

    python src/check_splits.py --isic data/isic2019_256 --external external --out results/stage1
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

ARTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
THR = 0.6  # threshold used by Bissoto et al. to binarise the inferred artifact probabilities


def md(df):
    return "```\n" + df.to_string() + "\n```"


def load_splits(trap_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(trap_dir, "*_bias_*_*.csv"))):
        m = re.match(r"(train|val|test)_bias_([\d.]+)_(\d+)\.csv", os.path.basename(f))
        if m:
            part, bias, seed = m.groups()
            out[(float(bias), int(seed), part)] = pd.read_csv(f, index_col=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isic", required=True, help="folder made by prepare_isic2019.py")
    ap.add_argument("--external", default="external")
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = ["# Stage 1 — split checks\n"]

    gt = pd.read_csv(os.path.join(a.isic, "ISIC_2019_Training_GroundTruth.csv"))
    meta = pd.read_csv(os.path.join(a.isic, "ISIC_2019_Training_Metadata.csv"))
    # ISIC 2019 names ~2k MSK images '<id>_downsampled'; the trap sets use '<id>'
    for d in (gt, meta):
        d["image"] = d["image"].str.replace("_downsampled", "", regex=False)
    classes = [c for c in gt.columns if c != "image"]
    gt["dx"] = gt[classes].idxmax(axis=1)
    info = gt[["image", "dx"]].merge(meta, on="image", how="left")
    splits = load_splits(os.path.join(a.external, "artifact-generalization-skin", "trap_sets"))
    inferred = pd.read_csv(os.path.join(a.external, "artifact-generalization-skin", "isic_inferred_wocarcinoma.csv"), index_col=0)

    # 1. meaning of the label
    lab = inferred[["image", "label"]].merge(info[["image", "dx"]], on="image", how="left")
    ct = pd.crosstab(lab["dx"].fillna("not in ISIC 2019 GT"), lab["label"])
    ct.to_csv(os.path.join(a.out, "label_vs_ground_truth.csv"))
    rep += ["## 1. Label of the trap sets vs ISIC 2019 ground truth\n",
            f"ISIC 2019 GT: {len(gt)} images. Images with inferred artifact labels: {len(inferred)}.\n",
            md(ct), "\n",
            "Classes of ISIC 2019 that are NOT in the trap sets: "
            + ", ".join(f"{k} ({v})" for k, v in gt.loc[~gt.image.isin(inferred.image), "dx"].value_counts().items()) + "\n"]

    # 2. lesion leakage
    has_lid = info["lesion_id"].notna()
    rep += ["## 2. Lesion leakage\n",
            f"lesion_id is known for {has_lid.sum()} of {len(info)} ISIC 2019 images "
            f"({info.loc[has_lid, 'lesion_id'].nunique()} distinct lesions). Images without lesion_id are counted as their own lesion.\n"]
    lid = dict(zip(info["image"], info["lesion_id"].fillna(info["image"])))
    rows = []
    for (bias, seed, part), d in splits.items():
        if part != "test":
            continue
        tr = set(splits[(bias, seed, "train")]["image"].map(lid))
        va = set(splits[(bias, seed, "val")]["image"].map(lid))
        te_l = d["image"].map(lid)
        rows.append(dict(bias=bias, split=seed, n_test=len(d),
                         test_imgs_lesion_in_train=int(te_l.isin(tr).sum()),
                         test_imgs_lesion_in_val=int(te_l.isin(va).sum()),
                         val_imgs_lesion_in_train=int(splits[(bias, seed, "val")]["image"].map(lid).isin(tr).sum()),
                         shared_lesions_train_test=len(tr & set(te_l))))
    L = pd.DataFrame(rows).sort_values(["bias", "split"])
    L["pct_test_leaked"] = (100 * L.test_imgs_lesion_in_train / L.n_test).round(2)
    L.to_csv(os.path.join(a.out, "lesion_leakage.csv"), index=False)
    rep += [md(L.groupby("bias")[["n_test", "test_imgs_lesion_in_train", "pct_test_leaked", "val_imgs_lesion_in_train"]]
               .mean().round(1)), "\n"]

    # 3. bias per level
    rows = []
    for (bias, seed, part), d in splits.items():
        b = d[ARTS] > THR
        r = dict(bias=bias, split=seed, part=part, n=len(d), pos_rate=d["label"].mean())
        for art in ["dark_corner", "hair", "gel_bubble", "ruler"]:
            r[f"corr_{art}"] = np.corrcoef(b[art], d["label"])[0, 1] if b[art].std() > 0 else 0.0
        rows.append(r)
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(a.out, "bias_per_split.csv"), index=False)
    rep += ["## 3. Artifact–label correlation (mean over 10 splits; artifacts binarised at 0.6)\n",
            md(B.groupby(["bias", "part"]).mean(numeric_only=True).drop(columns="split").round(3)), "\n"]

    # 4. coverage
    man = os.path.join(a.isic, "manifest.csv")
    if os.path.exists(man):
        have = set(pd.read_csv(man)["image"].str.replace("_downsampled", "", regex=False))
        need = set(inferred["image"])
        rep += ["## 4. Coverage\n", f"Images needed by the splits: {len(need)}; missing from the resized folder: {len(need - have)}\n"]

    open(os.path.join(a.out, "split_checks.md"), "w").write("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
