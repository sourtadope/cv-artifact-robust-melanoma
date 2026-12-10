"""Evaluate a trained EPVT checkpoint (DomainBed .pkl) on the trap validation and test parts.

The released test script of EPVT only evaluates external datasets; this script uses EPVT's own model class, its own
evaluation transform (MelanomaDataset: resize 224, ImageNet normalisation) and writes the same files as train_erm.py
(metrics.json, pred_test.csv), so the run enters analysis.py like every other run.

    python src/epvt_eval.py --epvt /kaggle/working/epvt --ckpt /kaggle/working/epvt/results/full/epvt_full.pkl \
        --images /kaggle/working/epvt/isic_images_plain --splits <trap_sets> --bias 1 --split 1 --out results/epvt
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epvt", required=True, help="EPVT working copy (with the patched domainbed package)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--bias", default="1"), ap.add_argument("--split", default="1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0, help="training steps, recorded in metrics.json")
    ap.add_argument("--out", default="results/epvt")
    a = ap.parse_args()
    sys.path.insert(0, a.epvt)
    from domainbed import algorithms, datasets

    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cls = algorithms.get_algorithm_class(sd["args"]["algorithm"])
    # train_epvt.py records len(dataset) - len(test_envs) domains, but trains prompts for all domain folders;
    # take the number of domains from the saved prompt tensor instead
    n_dom = sd["model_dict"]["prompt_tokens_u"].shape[0] if "prompt_tokens_u" in sd["model_dict"] else sd["model_num_domains"]
    alg = cls(sd["model_input_shape"], sd["model_num_classes"], n_dom, sd["model_hparams"])
    alg.load_state_dict(sd["model_dict"])
    alg = alg.cuda().eval()

    def run(part):
        df = pd.read_csv(os.path.join(a.splits, f"{part}_bias_{a.bias}_{a.split}.csv"), index_col=0).reset_index(drop=True)
        ds = datasets.MelanomaDataset(df=df, imfolder=a.images.rstrip("/") + "/")
        ys, ps = [], []
        with torch.no_grad():
            # plain DataLoader in file order (EPVT's FastDataLoader shuffles, which would break the image ↔ prediction pairing)
            for x, y in torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=4):
                z = alg.predict(x.cuda())
                ps.append(torch.softmax(z.float(), 1)[:, 1].cpu().numpy())
                ys.append(np.asarray(y))
        y, p = np.concatenate(ys).astype(int), np.concatenate(ps)
        return df, y, p

    tag = f"epvt_vit_b_16_bias{float(a.bias):g}_split{a.split}_seed{a.seed}"
    out = os.path.join(a.out, tag)
    os.makedirs(out, exist_ok=True)
    _, yv, pv = run("val")
    df, y, p = run("test")
    res = dict(tag=tag, method="epvt", lam=None, types=None, backbone="vit_b_16", bias=float(a.bias), split=int(a.split),
               seed=a.seed, steps=a.steps, best_val_auc=float(roc_auc_score(yv, pv)),
               test_auc=float(roc_auc_score(y, p)), test_bacc=float(balanced_accuracy_score(y, p > 0.5)),
               test_n=int(len(y)), test_pos=int(y.sum()))
    pd.DataFrame(dict(image=df["image"], y=y, p=p)).to_csv(os.path.join(out, "pred_test.csv"), index=False)
    json.dump(dict(backbone="vit_b_16", method="epvt", ckpt=a.ckpt, hparams=sd["model_hparams"]),
              open(os.path.join(out, "config.json"), "w"), indent=1, default=str)
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
