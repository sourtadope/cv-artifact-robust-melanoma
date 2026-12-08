"""Download ISIC 2019 (training part) and store a resized copy.

Every image is resized so that its SHORTER side is `--size` px (aspect ratio kept) and saved as JPEG.
Images are read straight from the zip, so the 9 GB archive never has to be unpacked.

    python src/prepare_isic2019.py --out /kaggle/working/isic2019_256 --download
    python src/prepare_isic2019.py --out data/isic2019_256 --zip ISIC_2019_Training_Input.zip --gt ... --meta ...
"""
import argparse
import io
import os
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image

# Official links from https://challenge.isic-archive.com/data/ (checked 8 Dec 2026; the older
# isic-challenge-data bucket no longer serves these files)
BASE = "https://isic-archive.s3.amazonaws.com/challenges/2019/"
FILES = {
    "zip": "ISIC_2019_Training_Input.zip",
    "gt": "ISIC_2019_Training_GroundTruth.csv",
    "meta": "ISIC_2019_Training_Metadata.csv",
}


def download(name, dest_dir):
    path = os.path.join(dest_dir, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print("already there:", path)
        return path
    print("downloading", name, "...", flush=True)
    t = time.time()
    subprocess.run(["wget", "-q", "-O", path, BASE + name], check=True)
    size = os.path.getsize(path)
    print(f"  done in {time.time() - t:.0f} s, {size / 1e9:.2f} GB")
    with open(path, "rb") as f:
        head = f.read(64)
    ok = zipfile.is_zipfile(path) if name.endswith(".zip") else head.startswith(b"image")
    if not ok:
        os.remove(path)
        raise SystemExit(f"Download of {name} failed (got {size} bytes starting with {head[:40]!r}). "
                         f"Check the link on https://challenge.isic-archive.com/data/")
    return path


def resize_bytes(data, size, quality):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), w, h, im.size[0], im.size[1]


def worker(args):
    zip_path, names, out_img, size, quality = args
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for n in names:
            image_id = os.path.splitext(os.path.basename(n))[0]
            out = os.path.join(out_img, image_id + ".jpg")
            data, w, h, w2, h2 = resize_bytes(zf.read(n), size, quality)
            with open(out, "wb") as f:
                f.write(data)
            rows.append((image_id, w, h, w2, h2))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder (images/ + csv files)")
    ap.add_argument("--download", action="store_true", help="download the official files first")
    ap.add_argument("--tmp", default="/tmp/isic2019_raw", help="where the downloaded zip is kept")
    ap.add_argument("--zip"), ap.add_argument("--gt"), ap.add_argument("--meta")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (for a quick test)")
    a = ap.parse_args()

    if a.download:
        os.makedirs(a.tmp, exist_ok=True)
        a.zip, a.gt, a.meta = (download(FILES[k], a.tmp) for k in ("zip", "gt", "meta"))
    out_img = os.path.join(a.out, "images")
    os.makedirs(out_img, exist_ok=True)
    shutil.copy(a.gt, os.path.join(a.out, FILES["gt"]))
    shutil.copy(a.meta, os.path.join(a.out, FILES["meta"]))

    with zipfile.ZipFile(a.zip) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".jpg"))
    if a.limit:
        names = names[: a.limit]
    print(f"{len(names)} images -> {out_img} (shorter side {a.size} px)", flush=True)
    chunks = [names[i::a.workers * 4] for i in range(a.workers * 4)]
    t, rows = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(worker, [(a.zip, c, out_img, a.size, a.quality) for c in chunks])):
            rows += r
            print(f"  {len(rows)}/{len(names)}  ({time.time() - t:.0f} s)", flush=True)
    man = pd.DataFrame(rows, columns=["image", "orig_w", "orig_h", "w", "h"]).sort_values("image")
    man.to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    total = sum(os.path.getsize(os.path.join(out_img, f)) for f in os.listdir(out_img))
    print(f"done: {len(man)} images, {total / 1e9:.2f} GB, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
