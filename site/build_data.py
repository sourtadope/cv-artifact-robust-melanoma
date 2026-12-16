"""Collect every number the project page shows into assets/js/data.js (window.DATA = {...}).

Reads only files in results/ and paper/; run from the site folder:  python build_data.py
The page works from file:// and from any static web server, because the data is a script, not a fetch.
"""
import json
import os

import pandas as pd

R = os.environ.get("RESULTS", "../results")
D = {}

# ---------------------------------------------------------------- trap-set bias (mean over the 10 splits)
B = pd.read_csv(f"{R}/stage1/bias_per_split.csv").groupby(["bias", "part"]).mean(numeric_only=True).reset_index()
D["bias"] = [dict(bias=float(r.bias), part=r.part, n=round(r.n), pos=round(r.pos_rate, 4), ruler=round(r.corr_ruler, 4),
                  dark_corner=round(r.corr_dark_corner, 4), hair=round(r.corr_hair, 4), gel_bubble=round(r.corr_gel_bubble, 4))
             for r in B.itertuples() if r.part in ("train", "test")]

# ---------------------------------------------------------------- runs (one row per trained model)
runs = []
F = pd.read_csv(f"{R}/final/all_runs.csv")
for r in F.itertuples():
    runs.append(dict(split_set="published", backbone="resnet50", split=1, bias=float(r.bias), method=r.method, seed=int(r.seed),
                     val=round(r.best_val_auc, 4), test=round(r.test_auc, 4)))
g = json.load(open("../paper/grouped_runs.json"))
for r in g["runs"]:
    runs.append(dict(split_set="grouped", backbone="resnet50", split=1, bias=1.0, method="erm" if r["name"] == "ERM" else "cons_lam1",
                     seed=0, val=round(r["val"], 4), test=round(r["test"], 4)))
O = f"{R}/overnight/all_runs.csv"
if os.path.exists(O):
    for r in pd.read_csv(O).itertuples():
        row = dict(split_set="grouped" if r.split_set == "grouped" else "published", backbone=r.backbone, split=int(r.split),
                   bias=float(r.bias), method=r.method, seed=int(r.seed), val=round(r.best_val_auc, 4), test=round(r.test_auc, 4))
        key = lambda x: (x["split_set"], x["backbone"], x["split"], x["bias"], x["method"], x["seed"])
        if key(row) not in {key(x) for x in runs}:
            runs.append(row)
A = f"{R}/ablations/runs.csv"
if os.path.exists(A):
    for r in pd.read_csv(A).itertuples():
        row = dict(split_set="published", backbone=r.backbone, split=1, bias=1.0, method=r.method, seed=int(r.seed),
                   val=round(r.best_val_auc, 4), test=round(r.test_auc, 4))
        key = lambda x: (x["split_set"], x["backbone"], x["split"], x["bias"], x["method"], x["seed"])
        if key(row) not in {key(x) for x in runs}:
            runs.append(row)
D["runs"] = runs

# ---------------------------------------------------------------- paired bootstrap (mine - ERM, same seed and test images)
pairs = []
for r in pd.read_csv(f"{R}/final/paired_bootstrap.csv").itertuples():
    pairs.append(dict(split_set="published", backbone="resnet50", split=1, bias=float(r.bias), method=r.method, seed=int(r.seed),
                      d=round(r.diff, 4), lo=round(r.ci_lo, 4), hi=round(r.ci_hi, 4)))
O = f"{R}/overnight/paired_bootstrap.csv"
if os.path.exists(O):
    for r in pd.read_csv(O).itertuples():
        pairs.append(dict(split_set="grouped" if r.split_set == "grouped" else "published", backbone=r.backbone, split=int(r.split),
                          bias=float(r.bias), method=r.method, seed=int(r.seed), d=round(r.diff, 4), lo=round(r.ci_lo, 4), hi=round(r.ci_hi, 4)))
seen, uniq = set(), []
for p in pairs:
    k = (p["split_set"], p["backbone"], p["split"], p["bias"], p["method"], p["seed"])
    if k not in seen:
        seen.add(k); uniq.append(p)
D["pairs"] = uniq

# ---------------------------------------------------------------- sensitivity to synthetic artifacts
def sens(path, label):
    X = pd.read_csv(path)
    return dict(label=label, n=int(X.n.iloc[0]),
                rows=[dict(model=r.model, artifact=r.artifact, dp=round(r.mean_dp, 4), absdp=round(r.mean_abs_dp, 4), flip=round(r.flip_rate, 4))
                      for r in X.itertuples()])
D["sens"] = {"seed1": sens(f"{R}/final/sensitivity.csv", "ResNet-50, seed 1")}
if os.path.exists(f"{R}/overnight/sensitivity_heldout.csv"):
    D["sens"]["heldout"] = sens(f"{R}/overnight/sensitivity_heldout.csv", "ResNet-50, seed 0, held-out types")

# ---------------------------------------------------------------- real-artifact subgroups (mean over seeds)
G = pd.read_csv(f"{R}/final/subgroups.csv")
G = G.groupby(["method", "artifact", "present"]).agg(auc=("auc", "mean"), n=("n", "mean")).reset_index()
D["sub"] = [dict(method=r.method, artifact=r.artifact, present=bool(r.present), auc=round(r.auc, 4), n=int(r.n)) for r in G.itertuples()]

# ---------------------------------------------------------------- image source
if os.path.exists(f"{R}/overnight/source.json"):
    D["source"] = json.load(open(f"{R}/overnight/source.json"))

# ---------------------------------------------------------------- demo predictions (8 images x 8 variants, seed-1 models)
Y = pd.read_csv(f"{R}/final/demo_predictions.csv")
D["demo"] = [dict(row=int(r.row), variant=r.variant, label=int(r.label), erm=round(r.ERM, 3), mine=round(r.Consistency, 3)) for r in Y.itertuples()]

# ---------------------------------------------------------------- audit numbers
gc = json.load(open("../paper/grouped_checks.json"))
D["audit"] = dict(leak_pct_min=42, leak_pct_max=49, label_ok=3741, grouped_leak=gc["pct_test_leaked_after"],
                  moved=round(gc["sizes_mean"]["moved_images"]))
D["epvt_pilot"] = dict(steps=51, minutes=7.9, batch="13 × 5")
if os.path.exists(f"{R}/overnight/epvt.json"):
    D["epvt"] = json.load(open(f"{R}/overnight/epvt.json"))

D["abstract"] = json.load(open("../paper/texts.json"))["ABSTRACT_TEXT"]
os.makedirs("assets/js", exist_ok=True)
open(os.environ.get("DATA_OUT", "assets/js/data.js"), "w").write("window.DATA = " + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";\n")
print({k: len(v) if isinstance(v, (list, dict)) else v for k, v in D.items()})
