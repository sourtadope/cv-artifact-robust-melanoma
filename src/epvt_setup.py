"""Make the released EPVT code runnable on Kaggle/Colab without changing the method.

The released script has hard-coded absolute paths of the authors' server and requires wandb.
This script
  1. copies external/EPVT to a working folder and replaces ONLY those paths (listed in the printout),
  2. builds the artifact-domain folders that EPVT trains on (same rule as EPVT/data_proc/grouping.py,
     using the authors' own train_0bias.csv), as symbolic links to the resized ISIC images.

    python src/epvt_setup.py --epvt external/EPVT --images /kaggle/input/isic2019-256/images \
        --splits external/artifact-generalization-skin/trap_sets --ood_root /path/with/datasets --work /kaggle/working/epvt
Then (see notebook):
    cd /kaggle/working/epvt && WANDB_MODE=disabled python -m domainbed.scripts.train_epvt --data_dir ./domainbed/data/ \
        --steps 1501 --dataset SKIN --test_env 0 --algorithm DoPrompt_group_decompose --output_dir results/exp \
        --hparams '{"lr": 5e-6, "lr_classifier": 5e-5, "batch_size": 26, "wd_classifier": 1e-5, "prompt_dim": 10}' --exp epvt_bias0_split1
"""
import argparse
import os
import shutil

import pandas as pd

DOMAINS = ["dark_corner", "hair", "gel_bubble", "ruler", "clean"]


def patch(path, pairs, cpu_test=False):
    s = open(path).read()
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new)
            print(f"  patched {os.path.basename(path)}: {old[:70]!r} -> {new[:70]!r}")
    if cpu_test:  # only for an offline code test without GPU and without weight download
        s = s.replace('device="cuda"', 'device="cpu"').replace(".cuda()", "")
        s = s.replace("vit_b_16(pretrained=True", "vit_b_16(pretrained=False")
    open(path, "w").write(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epvt", default="external/EPVT")
    ap.add_argument("--images", required=True, help="folder with <ISIC id>.jpg")
    ap.add_argument("--splits", required=True, help="artifact-generalization-skin/trap_sets")
    ap.add_argument("--ood_root", default="", help="folder that contains artifact-generalization-skin/datasets/... images")
    ap.add_argument("--work", required=True)
    ap.add_argument("--bias", default="0"), ap.add_argument("--split", default="1")
    ap.add_argument("--cpu_test", action="store_true")
    a = ap.parse_args()

    if os.path.exists(a.work):
        shutil.rmtree(a.work)
    shutil.copytree(a.epvt, a.work, ignore=shutil.ignore_patterns(".git", "*.pyc", "__pycache__"))
    splits, src_images = os.path.abspath(a.splits) + "/", os.path.abspath(a.images) + "/"
    # EPVT's own val/test loader opens <imfolder><id>.jpg, but ISIC 2019 stores ~2k MSK images as
    # <id>_downsampled.jpg -> give EPVT a folder of links with the plain ids.
    images = os.path.join(os.path.abspath(a.work), "isic_images_plain") + "/"
    os.makedirs(images, exist_ok=True)
    for f in os.listdir(src_images):
        if f.endswith(".jpg"):
            dst = os.path.join(images, f.replace("_downsampled", ""))
            if not os.path.exists(dst):
                os.symlink(os.path.join(src_images, f), dst)
    ood = (os.path.abspath(a.ood_root) + "/") if a.ood_root else "/nonexistent/"
    print("Path patches:")
    for f in ["domainbed/scripts/train_epvt.py", "domainbed/scripts/train_erm.py",
              "domainbed/scripts/test_epvt.py", "domainbed/scripts/test_erm.py"]:
        p = os.path.join(a.work, f)
        if os.path.exists(p):
            patch(p, [
                ("'/mount/neuron/Lamborghini/dir/pythonProject/MICCAI/prompt_derm/data_proc/'", repr(splits)),
                ("'/mount/neuron/Lamborghini/dir/pythonProject/CVPR/data/ISIC_2019_Training/'", repr(images)),
                ("'/mount/neuron/Lamborghini/dir/pythonProject/MICCAI/'", repr(ood)),
                ("test_bias_0_1.csv", f"test_bias_{a.bias}_{a.split}.csv"),
                ("val_bias_0_1.csv", f"val_bias_{a.bias}_{a.split}.csv"),
            ], a.cpu_test)
    # unused debugging import (torchsnooper needs pkg_resources, missing in new Python environments)
    patch(os.path.join(a.work, "domainbed/lib/metrics.py"), [("\nimport torchsnooper\n", "\n# import torchsnooper  (unused, disabled)\n")])
    patch(os.path.join(a.work, "domainbed/algorithms.py"),
          [("    import torchsnooper\n    @torchsnooper.snoop()\n", "    # torchsnooper debug decorator removed (Mixup baseline only, not used by EPVT)\n")])
    if a.cpu_test:
        for f in ["domainbed/algorithms.py", "domainbed/networks.py", "domainbed/lib/misc.py"]:
            patch(os.path.join(a.work, f), [], True)

    # Artifact domains with the rule of EPVT/data_proc/grouping.py: an image goes to the artifact
    # (dark_corner, hair, gel_bubble, ruler) with the highest inferred probability, or to "clean" if that
    # probability is <= 0.65. Re-implemented so that every bias level / split can be used; for bias 0 /
    # split 1 it reproduces the authors' train_0bias.csv exactly (checked below).
    inferred = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(a.splits)), "isic_inferred_wocarcinoma.csv"), index_col=0)
    train = pd.read_csv(os.path.join(a.splits, f"train_bias_{a.bias}_{a.split}.csv"), index_col=0)
    x = inferred[inferred.image.isin(train.image)].set_index("image")
    probs = x[DOMAINS[:4]]
    dom = probs.idxmax(axis=1).where(probs.max(axis=1) > 0.65, "clean")
    df = pd.DataFrame({"image": dom.index, "domain": dom.values, "label": x["label"].values})
    if (a.bias, a.split) == ("0", "1"):
        ref = pd.read_csv(os.path.join(a.epvt, "data_proc", "train_0bias.csv"), index_col=0).set_index("image")
        ref_dom = ref[DOMAINS].apply(lambda r: next(c for c in DOMAINS if r[c] == 1), axis=1)
        agree = (df.set_index("image")["domain"] == ref_dom.reindex(df.image).values).mean()
        print(f"agreement with the authors' train_0bias.csv: {100 * agree:.2f} %")
    root = os.path.join(a.work, "domainbed", "data", "ISIC2019_train")
    n_missing, counts = 0, {}
    for _, r in df.iterrows():
        dom = r["domain"]
        cls = "mel" if r["label"] == 1 else "ben"
        d = os.path.join(root, dom, cls)
        os.makedirs(d, exist_ok=True)
        src = os.path.join(images, r["image"] + ".jpg")
        if not os.path.exists(src):  # ISIC 2019 '_downsampled' MSK images
            src = os.path.join(images, r["image"] + "_downsampled.jpg")
        if not os.path.exists(src):
            n_missing += 1
            continue
        os.symlink(src, os.path.join(d, r["image"] + ".jpg"))
        counts[(dom, cls)] = counts.get((dom, cls), 0) + 1
    print("Domain folders:", root)
    print(pd.Series(counts).unstack().fillna(0).astype(int))
    print("missing images:", n_missing)


if __name__ == "__main__":
    main()
