"""Analysis of finished runs: seed summary, paired bootstrap, per-artifact subgroups, artifact sensitivity, demo predictions.

Run directories are those written by train_erm.py (metrics.json, pred_test.csv, best.pt).

    python src/analysis.py summary     --runs "results/**/metrics.json" --inferred <isic_inferred_wocarcinoma.csv> --out results/final
    python src/analysis.py sensitivity --data <isic256> --splits <trap_sets> --ckpt ERM=<dir> --ckpt Consistency=<dir> --out results/final
    python src/analysis.py demo        --data <isic256> --splits <trap_sets> --ckpt ERM=<dir> --ckpt Consistency=<dir> --out results/final
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ARTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]


def load_runs(pattern):
    rows = []
    for f in sorted(set(glob.glob(pattern, recursive=True))):
        d = os.path.dirname(f)
        if not os.path.exists(os.path.join(d, "pred_test.csv")):
            continue
        m = json.load(open(f))
        m["dir"] = d
        rows.append(m)
    R = pd.DataFrame(rows)
    # the same run can be present in several inputs: keep one per tag
    return R.drop_duplicates("tag").reset_index(drop=True) if len(R) else R


def boot_auc_diff(y, pa, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    idx = np.arange(len(y))
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if y[s].min() == y[s].max():
            continue
        d.append(roc_auc_score(y[s], pb[s]) - roc_auc_score(y[s], pa[s]))
    d = np.array(d)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def summary(a):
    os.makedirs(a.out, exist_ok=True)
    R = load_runs(a.runs)
    R["split_set"] = R["dir"].map(lambda d: "grouped" if "grouped" in d else "original")
    keep = ["tag", "method", "bias", "seed", "split_set", "best_val_auc", "test_auc", "test_bacc"]
    R[keep].sort_values(["split_set", "bias", "method", "seed"]).to_csv(os.path.join(a.out, "all_runs.csv"), index=False)
    out = {"runs": R[keep].sort_values(["split_set", "bias", "method", "seed"]).round(4).to_dict("records")}

    # mean +- std over seeds
    g = R.groupby(["split_set", "bias", "method"])
    S = g["test_auc"].agg(["mean", "std", "count"]).join(g["best_val_auc"].mean().rename("val_mean")).reset_index()
    S.to_csv(os.path.join(a.out, "seed_summary.csv"), index=False)
    out["seed_summary"] = S.round(4).to_dict("records")

    # paired bootstrap: each method vs ERM, same split set / bias / seed
    preds = {r.tag: pd.read_csv(os.path.join(r.dir, "pred_test.csv")) for r in R.itertuples()}
    P = []
    for r in R[R.method != "erm"].itertuples():
        base = R[(R.method == "erm") & (R.bias == r.bias) & (R.seed == r.seed) & (R.split_set == r.split_set)]
        if not len(base):
            continue
        A, B = preds[base.iloc[0].tag], preds[r.tag]
        M = A.merge(B, on="image", suffixes=("_a", "_b"))
        mean, lo, hi = boot_auc_diff(M["y_a"].values, M["p_a"].values, M["p_b"].values)
        P.append(dict(method=r.method, bias=r.bias, seed=r.seed, split_set=r.split_set, diff=mean, ci_lo=lo, ci_hi=hi))
    P = pd.DataFrame(P)
    P.to_csv(os.path.join(a.out, "paired_bootstrap.csv"), index=False)
    out["paired_vs_erm"] = P.round(4).to_dict("records")

    # per-artifact subgroups of the trap test (inferred labels > 0.6)
    inf = pd.read_csv(a.inferred, index_col=0).set_index("image")[ARTS]
    G = []
    for r in R.itertuples():
        d = preds[r.tag].join(inf, on="image")
        for art in ARTS:
            for has in (True, False):
                s = d[(d[art] > 0.6) == has]
                if s["y"].nunique() == 2 and len(s) >= 30:
                    G.append(dict(tag=r.tag, method=r.method, bias=r.bias, seed=r.seed, split_set=r.split_set,
                                  artifact=art, present=has, n=len(s), pos=int(s["y"].sum()),
                                  auc=roc_auc_score(s["y"], s["p"])))
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(a.out, "subgroups.csv"), index=False)
    Gm = G.groupby(["split_set", "bias", "method", "artifact", "present"]).agg(auc=("auc", "mean"), n=("n", "mean")).reset_index()
    out["subgroups_mean"] = Gm.round(4).to_dict("records")
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("SUMMARY_JSON_START")
    print(json.dumps(out, separators=(",", ":")))
    print("SUMMARY_JSON_END")


def load_model(run_dir, device):
    from train_erm import build_model
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    m, _ = build_model(cfg["backbone"], pretrained=False)
    m.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu"))
    return m.to(device).eval()


@torch.no_grad()
def probs(model, imgs, device):
    from data import EVAL_TF
    x = torch.stack([EVAL_TF(Image.fromarray(i)) for i in imgs]).to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        out = []
        for k in range(0, len(x), 64):
            out.append(model(x[k:k + 64]).float().softmax(1)[:, 1].cpu())
    return torch.cat(out).numpy()


def center224(path):
    """Same resize + centre crop as make_gallery.py, so demo tiles match the gallery pixel for pixel."""
    import cv2
    im = np.asarray(Image.open(path).convert("RGB"))
    s = 224 / min(im.shape[:2])
    im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    y0, x0 = (im.shape[0] - 224) // 2, (im.shape[1] - 224) // 2
    return np.ascontiguousarray(im[y0:y0 + 224, x0:x0 + 224])


def sensitivity(a):
    """Add each synthetic artifact type to clean trap-test images: how much does p(melanoma) move?"""
    from artifacts import FUNCS, TYPES, lesion_mask
    from data import isic_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.splits, f"test_bias_{a.bias}_1.csv"), index_col=0)
    clean = df[(df[ARTS] < 0.3).all(axis=1)]
    clean = clean.sample(min(a.n, len(clean)), random_state=0)
    imgs = [center224(isic_path(os.path.join(a.data, "images"), i)) for i in clean["image"]]
    masks = [lesion_mask(i) for i in imgs]
    rows = []
    for spec in a.ckpt:
        name, d = spec.split("=", 1)
        m = load_model(d, device)
        p0 = probs(m, imgs, device)
        for t in TYPES + ["occlusion"]:
            art = [FUNCS[t](im, np.random.default_rng([7, k]), mk) for k, (im, mk) in enumerate(zip(imgs, masks))]
            p1 = probs(m, art, device)
            rows.append(dict(model=name, artifact=t, n=len(imgs), mean_dp=float(np.mean(p1 - p0)),
                             mean_abs_dp=float(np.mean(np.abs(p1 - p0))),
                             flip_rate=float(np.mean((p0 > 0.5) != (p1 > 0.5)))))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)
    print("SENS_JSON_START")
    print(json.dumps(S.round(4).to_dict("records"), separators=(",", ":")))
    print("SENS_JSON_END")


def demo(a):
    """Predictions for the exact tiles of make_gallery.py (same images, same random seeds) — for the website demo."""
    from artifacts import FUNCS, TYPES, lesion_mask
    from data import isic_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pick = pd.read_csv(a.gallery_csv, index_col=0)
    tiles, meta = [], []
    for k, (_, r) in enumerate(pick.iterrows()):
        im = center224(isic_path(os.path.join(a.data, "images"), r["image"]))
        m = lesion_mask(im)
        ts = [im, im]  # index 1 is the mask panel in the gallery; keep positions aligned
        for t in TYPES + ["occlusion"]:
            ts.append(FUNCS[t](im, np.random.default_rng([0, k, len(ts)]), m))
        for j, t in enumerate(ts):
            if j == 1:
                continue
            tiles.append(t)
            meta.append(dict(row=k, image=r["image"], label=int(r["label"]),
                             variant=(["original", "mask"] + TYPES + ["occlusion"])[j]))
    res = pd.DataFrame(meta)
    for spec in a.ckpt:
        name, d = spec.split("=", 1)
        res[name] = probs(load_model(d, device), tiles, device)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "demo_predictions.csv"), index=False)
    print("DEMO_JSON_START")
    print(json.dumps(res.round(4).to_dict("records"), separators=(",", ":")))
    print("DEMO_JSON_END")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["summary", "sensitivity", "demo"])
    ap.add_argument("--runs", default="results/**/metrics.json")
    ap.add_argument("--inferred")
    ap.add_argument("--data"), ap.add_argument("--splits")
    ap.add_argument("--bias", default="1")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--gallery_csv", default="results/stage3/artifact_gallery_images.csv")
    ap.add_argument("--out", default="results/final")
    a = ap.parse_args()
    dict(summary=summary, sensitivity=sensitivity, demo=demo)[a.cmd](a)
