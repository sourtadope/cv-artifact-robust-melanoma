"""Visual check of the artifact synthesiser: rows = ISIC images, columns = original, lesion mask, each artifact type.

    python src/make_gallery.py --data /kaggle/input/.../isic2019_256 --splits external/.../trap_sets --out results/stage3
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from artifacts import FUNCS, TYPES, lesion_mask
from data import isic_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="results/stage3")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.splits, "train_bias_0_1.csv"), index_col=0)
    # clean images only (no inferred artifact above 0.3), half melanoma, half benign
    arts = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
    clean = df[(df[arts] < 0.3).all(axis=1)]
    pick = pd.concat([clean[clean.label == 1].sample(a.n // 2, random_state=a.seed),
                      clean[clean.label == 0].sample(a.n - a.n // 2, random_state=a.seed)])
    cols = ["original", "lesion mask"] + TYPES + ["occlusion (ablation)"]
    rows = []
    for k, (_, r) in enumerate(pick.iterrows()):
        im = np.asarray(Image.open(isic_path(os.path.join(a.data, "images"), r["image"])).convert("RGB"))
        s = a.size / min(im.shape[:2])
        im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        y0, x0 = (im.shape[0] - a.size) // 2, (im.shape[1] - a.size) // 2
        im = im[y0:y0 + a.size, x0:x0 + a.size]
        m = lesion_mask(im)
        vis = im.copy()
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        tiles = [im, vis]
        for t in TYPES + ["occlusion"]:
            tiles.append(FUNCS[t](im, np.random.default_rng([a.seed, k, len(tiles)]), m))
        rows.append(np.concatenate(tiles, axis=1))
    grid = np.concatenate(rows, axis=0)
    head = np.full((40, grid.shape[1], 3), 255, np.uint8)
    for j, c in enumerate(cols):
        cv2.putText(head, c, (j * a.size + 6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    grid = np.concatenate([head, grid], axis=0)
    path = os.path.join(a.out, "artifact_gallery.jpg")
    Image.fromarray(grid).save(path, quality=90)
    pick[["image", "label"]].to_csv(os.path.join(a.out, "artifact_gallery_images.csv"))
    print("saved", path, grid.shape)


if __name__ == "__main__":
    main()
