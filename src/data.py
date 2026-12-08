"""Datasets and transforms.

ISIC 2019 images come from the folder made by prepare_isic2019.py (images/<id>.jpg).
Splits are the trap sets of Bissoto et al. 2022 (train/val/test_bias_<b>_<k>.csv).
External (OOD) test sets use the csv files shipped in artifact-generalization-skin/datasets;
their images are looked up by file name anywhere under --ood_root.
"""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Same augmentation and evaluation resize as EPVT (domainbed/datasets.py), so baselines are matched.
TRAIN_TF = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomRotation(45),
    transforms.ColorJitter(hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]


def trap_csv(splits_dir, part, bias, split):
    b = ("%g" % bias)  # 0 -> "0", 0.3 -> "0.3", 1.0 -> "1"
    return os.path.join(splits_dir, f"{part}_bias_{b}_{split}.csv")


def isic_path(img_dir, image_id):
    """ISIC 2019 ships ~2k MSK images as '<id>_downsampled.jpg', while the trap-set csv files use '<id>'."""
    p = os.path.join(img_dir, image_id + ".jpg")
    return p if os.path.exists(p) else os.path.join(img_dir, image_id + "_downsampled.jpg")


class ISICDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform):
        self.df = pd.read_csv(csv_path, index_col=0).reset_index(drop=True)
        self.img_dir, self.transform = img_dir, transform
        self.labels = self.df["label"].astype(int).values
        self.paths = [isic_path(img_dir, n) for n in self.df["image"]]
        missing = sum(not os.path.exists(q) for q in self.paths)
        if missing:
            raise FileNotFoundError(f"{missing} images of {csv_path} not found in {img_dir}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        return self.transform(im), int(self.labels[i])


# name -> (csv relative to artifact-generalization-skin/datasets, id column, extension)
OOD_SETS = {
    "derm7pt_derm": ("edraAtlas/atlas-dermato-all.csv", "image", ".jpg"),
    "derm7pt_clin": ("edraAtlas/atlas-clinical-all.csv", "image", ".jpg"),
    "ph2": ("ph2images/ph2.csv", "image", ".png"),
    "pad_ufes20": ("pad-ufes/padufes-test-wocarc.csv", "img_id", ""),
}


def index_images(root):
    idx = {}
    for dp, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                idx.setdefault(f, os.path.join(dp, f))
    return idx


class OODDataset(Dataset):
    def __init__(self, name, csv_root, ood_root, transform=EVAL_TF, index=None):
        rel, col, ext = OOD_SETS[name]
        df = pd.read_csv(os.path.join(csv_root, rel))
        index = index if index is not None else index_images(ood_root)
        names = df[col].astype(str) + ext
        # some copies use a different extension; fall back to the stem
        stems = {os.path.splitext(k)[0]: v for k, v in index.items()}
        paths = [index.get(n) or stems.get(os.path.splitext(n)[0]) for n in names]
        df["path"] = paths
        self.missing = int(df["path"].isna().sum())
        self.df = df[df["path"].notna()].reset_index(drop=True)
        self.labels = self.df["label"].astype(int).values
        self.transform, self.name = transform, name

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        im = Image.open(self.df.at[i, "path"]).convert("RGB")
        return self.transform(im), int(self.labels[i])


class PairDataset(ISICDataset):
    """Returns (x, x', y): the same augmented view without and with synthetic artifacts.
    The random augmentation is replayed with the same seed, so x and x' differ only by the inserted artifacts."""

    def __init__(self, csv_path, img_dir, transform, types, seed=0):
        super().__init__(csv_path, img_dir, transform)
        self.types, self.seed = list(types), seed
        self.epoch = 0

    def __getitem__(self, i):
        import random

        import numpy as np

        from artifacts import add_artifacts
        im = Image.open(self.paths[i]).convert("RGB")
        rng = np.random.default_rng([self.seed, self.epoch, i])
        art, _ = add_artifacts(np.asarray(im), self.types, rng)
        s = int(rng.integers(2 ** 31))
        random.seed(s), torch.manual_seed(s)
        x = self.transform(im)
        random.seed(s), torch.manual_seed(s)
        x2 = self.transform(Image.fromarray(art))
        return x, x2, int(self.labels[i])
