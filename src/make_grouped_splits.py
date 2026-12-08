"""Lesion-grouped versions of the trap sets of Bissoto et al. (2022).

Stage 1 found that ~60 % of the test images of every trap split share a lesion_id with a training image
(HAM10000 and BCN20000 contain several images of the same lesion). Here every lesion is moved, with all of
its images, into ONE part of the split: the part that already holds most of its images (ties -> test, so
that the test set keeps its size as far as possible). Bias levels are kept as far as the regrouping allows;
check_splits.py reports the resulting artifact-label correlations, so the change is measured, not assumed.

    python src/make_grouped_splits.py --isic <folder with ISIC_2019_Training_Metadata.csv> \
        --splits external/artifact-generalization-skin/trap_sets --out data/trap_sets_grouped
"""
import argparse
import glob
import os
import re

import pandas as pd

ORDER = {"test": 0, "train": 1, "val": 2}  # tie-break: test first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isic", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = pd.read_csv(os.path.join(a.isic, "ISIC_2019_Training_Metadata.csv"))
    meta["image"] = meta["image"].str.replace("_downsampled", "", regex=False)
    lid = dict(zip(meta["image"], meta["lesion_id"].fillna(meta["image"])))

    keys = sorted({re.sub(r"^(train|val|test)_", "", os.path.basename(f))
                   for f in glob.glob(os.path.join(a.splits, "*_bias_*_*.csv"))})
    rows = []
    for key in keys:
        parts = {p: pd.read_csv(os.path.join(a.splits, f"{p}_{key}"), index_col=0) for p in ORDER}
        allp = pd.concat([d.assign(part=p) for p, d in parts.items()], ignore_index=True)
        allp["lesion"] = allp["image"].map(lid).fillna(allp["image"])
        cnt = allp.groupby(["lesion", "part"]).size().unstack(fill_value=0)
        target = cnt.apply(lambda r: max(r.index, key=lambda p: (r[p], -ORDER[p])), axis=1)
        allp["new_part"] = allp["lesion"].map(target)
        moved = int((allp["new_part"] != allp["part"]).sum())
        for p in ORDER:
            d = allp[allp["new_part"] == p].drop(columns=["part", "new_part", "lesion"])
            d.to_csv(os.path.join(a.out, f"{p}_{key}"))
        sizes = allp["new_part"].value_counts()
        rows.append(dict(split=key.replace(".csv", ""), moved_images=moved,
                         **{f"n_{p}_before": len(parts[p]) for p in ORDER},
                         **{f"n_{p}_after": int(sizes.get(p, 0)) for p in ORDER}))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(a.out, "regrouping_summary.csv"), index=False)
    print(S.describe().round(1).to_string())


if __name__ == "__main__":
    main()
