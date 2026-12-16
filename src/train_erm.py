"""ERM baseline (and the training loop the proposed method will extend).

Pilot (time one epoch):
    python src/train_erm.py --data /kaggle/input/isic2019-256 --splits external/artifact-generalization-skin/trap_sets \
        --backbone resnet50 --bias 0 --split 1 --epochs 1 --out results/pilot
Full run:
    python src/train_erm.py ... --epochs 20 --eval_test --ood_root /path/to/ood --out results/erm
"""
import argparse
import json
import os
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from artifacts import TYPES
from data import EVAL_TF, OOD_SETS, TRAIN_TF, ISICDataset, OODDataset, PairDataset, index_images, trap_csv


def set_seed(s):
    random.seed(s), np.random.seed(s), torch.manual_seed(s), torch.cuda.manual_seed_all(s)


def build_model(name, pretrained=True):
    """torchvision weights, the same family EPVT uses (torchvision vit_b_16)."""
    if name == "resnet50":
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        head = m.fc
    elif name == "vit_b_16":
        m = torchvision.models.vit_b_16(weights="IMAGENET1K_V1" if pretrained else None)
        m.heads.head = nn.Linear(m.heads.head.in_features, 2)
        head = m.heads.head
    else:
        raise ValueError(name)
    return m, head


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            p = model(x.to(device, non_blocking=True)).float().softmax(1)[:, 1]
        ps.append(p.cpu()), ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def js_div(l1, l2):
    """Jensen-Shannon divergence between the softmax predictions of two logit tensors (batch mean)."""
    p, q = l1.softmax(1), l2.softmax(1)
    m = (0.5 * (p + q)).clamp_min(1e-8).log()
    kl = nn.functional.kl_div
    return 0.5 * (kl(m, p, reduction="batchmean") + kl(m, q, reduction="batchmean"))


DOMAINS = ["dark_corner", "hair", "gel_bubble", "ruler", "clean"]  # EPVT's artifact domains (see epvt_setup.py)


def artifact_domains(splits_dir, images):
    """EPVT's grouping rule: the artifact with the highest inferred probability, or 'clean' if that is <= 0.65."""
    inf = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(splits_dir)), "isic_inferred_wocarcinoma.csv"),
                      index_col=0).drop_duplicates("image").set_index("image")
    probs = inf.loc[list(images), DOMAINS[:4]]
    return probs.idxmax(axis=1).where(probs.max(axis=1) > 0.65, "clean").values


class DomainBalancedBatches(torch.utils.data.Sampler):
    """Every batch holds the same number of images from each artifact domain, drawn with replacement,
    as EPVT's per-domain loaders do (13 x 5 per step). Same number of images per epoch as plain shuffling."""

    def __init__(self, domains, per_domain, seed):
        self.groups = [np.flatnonzero(domains == d) for d in DOMAINS if (domains == d).any()]
        self.k, self.rng = per_domain, np.random.default_rng(seed)
        self.n_batches = len(domains) // (per_domain * len(self.groups))

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            b = np.concatenate([self.rng.choice(g, self.k, replace=True) for g in self.groups])
            yield self.rng.permutation(b).tolist()


def scores(y, p):
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")
    return dict(auc=auc, bacc=balanced_accuracy_score(y, p > 0.5), n=len(y), pos=int(y.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with images/ from prepare_isic2019.py")
    ap.add_argument("--splits", required=True, help="artifact-generalization-skin/trap_sets")
    ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "vit_b_16"])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="backbone lr (default 1e-4 resnet50, 2e-5 vit)")
    ap.add_argument("--lr_head", type=float, default=None, help="head lr (default 10x lr)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count()))
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true", help="only for offline code tests")
    ap.add_argument("--max_steps", type=int, default=0, help="stop each epoch after N steps (code test)")
    ap.add_argument("--eval_test", action="store_true", help="evaluate the best checkpoint on the trap test set")
    ap.add_argument("--ood_root", default="", help="folder with the external test images (optional)")
    ap.add_argument("--ood_csv_root", default="", help="artifact-generalization-skin/datasets")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--method", default="erm", choices=["erm", "consistency"],
                    help="consistency: L = CE(x) + CE(x') + lam * JS(p(x) || p(x')), x' = x with synthetic artifacts")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the JS consistency term (0 = augmentation only)")
    ap.add_argument("--balance", action="store_true",
                    help="EPVT's domain-balanced sampling (batch // 5 images per artifact domain) without its prompts")
    ap.add_argument("--types", default=",".join(TYPES),
                    help="artifact types to synthesise (comma list); 'occlusion' = generic ablation")
    a = ap.parse_args()

    lr = a.lr or (1e-4 if a.backbone == "resnet50" else 2e-5)
    lr_head = a.lr_head or 10 * lr
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and device.type == "cuda"
    types = [t for t in a.types.split(",") if t]
    if a.method == "erm":
        mname = "erm"
    elif types == ["occlusion"]:
        mname = f"occl_lam{a.lam:g}"
    else:
        held = [t for t in TYPES if t not in types]
        mname = f"cons_lam{a.lam:g}" + (f"_without_{'+'.join(held)}" if held else "")
    if a.balance:
        mname += "_balanced"
    tag = f"{mname}_{a.backbone}_bias{a.bias:g}_split{a.split}_seed{a.seed}"
    out = os.path.join(a.out, tag)
    os.makedirs(out, exist_ok=True)
    img_dir = os.path.join(a.data, "images")

    if a.method == "erm":
        tr = ISICDataset(trap_csv(a.splits, "train", a.bias, a.split), img_dir, TRAIN_TF)
    else:
        tr = PairDataset(trap_csv(a.splits, "train", a.bias, a.split), img_dir, TRAIN_TF, types, seed=a.seed)
    va = ISICDataset(trap_csv(a.splits, "val", a.bias, a.split), img_dir, EVAL_TF)
    g = torch.Generator().manual_seed(a.seed)
    if a.balance:
        doms = artifact_domains(a.splits, tr.df["image"])
        print("training images per artifact domain:", dict(zip(*np.unique(doms, return_counts=True))))
        tl = DataLoader(tr, batch_sampler=DomainBalancedBatches(doms, a.batch // len(DOMAINS), a.seed),
                        num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0 and a.method == "erm")
    else:
        tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                        generator=g, persistent_workers=a.workers > 0 and a.method == "erm")
    vl = DataLoader(va, 2 * a.batch, num_workers=a.workers, pin_memory=True)

    model, head = build_model(a.backbone, not a.no_pretrained)
    model.to(device)
    head_ids = {id(p) for p in head.parameters()}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": lr},
        {"params": head.parameters(), "lr": lr_head}], weight_decay=a.wd)
    steps_per_epoch = min(len(tl), a.max_steps) if a.max_steps else len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_head], total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=amp)
    crit = nn.CrossEntropyLoss()

    env = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               n_gpus=torch.cuda.device_count())
    cfg = dict(vars(a), lr=lr, lr_head=lr_head, amp=amp, n_train=len(tr), n_val=len(va),
               steps_per_epoch=steps_per_epoch, **env)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    print(json.dumps(cfg, indent=1))

    log, best, best_state = [], -1.0, None
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, losses, seen = time.time(), [], 0
        if hasattr(tr, "epoch"):
            tr.epoch = ep  # new artifacts every epoch (workers are re-created each epoch)
        for i, batch in enumerate(tl):
            if a.max_steps and i >= a.max_steps:
                break
            if a.method == "erm":
                x, y = batch
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    loss = crit(model(x), y)
            else:
                x, x2, y = (t.to(device, non_blocking=True) for t in batch)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(torch.cat([x, x2]))
                    l1, l2 = logits[: len(y)].float(), logits[len(y):].float()
                    loss = crit(l1, y) + crit(l2, y)
                    if a.lam > 0:
                        loss = loss + a.lam * js_div(l1, l2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt), scaler.update(), sched.step()
            losses.append(loss.item())
            seen += len(y)
            if i % 50 == 0:
                print(f"  ep {ep} step {i}/{steps_per_epoch} loss {loss.item():.4f} ({time.time() - t0:.0f} s)", flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train = time.time() - t0
        t1 = time.time()
        yv, pv = predict(model, vl, device, amp)
        sv = scores(yv, pv)
        t_eval = time.time() - t1
        row = dict(epoch=ep, train_loss=float(np.mean(losses)), val_auc=sv["auc"], val_bacc=sv["bacc"],
                   sec_train=round(t_train, 1), sec_val=round(t_eval, 1), img_per_sec=round(seen / t_train, 1),
                   max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0)
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out, "epochs.csv"), index=False)
        print(row, flush=True)
        if sv["auc"] > best:
            best = sv["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(out, "best.pt"))
    res = dict(tag=tag, method=mname, lam=a.lam if a.method != "erm" else None,
               types=",".join(types) if a.method != "erm" else None, backbone=a.backbone, bias=a.bias, split=a.split, seed=a.seed,
               epochs=a.epochs, best_val_auc=best)
    if a.eval_test:
        te = ISICDataset(trap_csv(a.splits, "test", a.bias, a.split), img_dir, EVAL_TF)
        y, p = predict(model, DataLoader(te, 2 * a.batch, num_workers=a.workers), device, amp)
        res.update({f"test_{k}": v for k, v in scores(y, p).items()})
        pd.DataFrame(dict(image=te.df["image"], y=y, p=p)).to_csv(os.path.join(out, "pred_test.csv"), index=False)
    if a.ood_root:
        idx = index_images(a.ood_root)
        for name in OOD_SETS:
            ds = OODDataset(name, a.ood_csv_root, a.ood_root, index=idx)
            if len(ds) == 0:
                print(f"OOD {name}: no images found, skipped")
                continue
            y, p = predict(model, DataLoader(ds, 2 * a.batch, num_workers=a.workers), device, amp)
            res.update({f"{name}_{k}": v for k, v in scores(y, p).items()}, **{f"{name}_missing": ds.missing})
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    runs = os.path.join(a.out, "runs.csv")
    old = [pd.read_csv(runs)] if os.path.exists(runs) else []
    pd.concat(old + [pd.DataFrame([res])], ignore_index=True).to_csv(runs, index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
