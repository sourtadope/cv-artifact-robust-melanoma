"""Inject result files into site/index.html (between /*DATA*/ and /*END*/).  cd site && python build_site_data.py"""
import json, os, re
import pandas as pd

F = "../results/final"
D = {}
nice = {"ruler": "ruler", "dark_corner": "dark corner", "hair": "hair", "gel_bubble": "gel bubble", "gel_border": "gel border",
        "ink": "ink", "patches": "colour patch", "patch": "colour patch", "occlusion": "grey boxes*"}
if os.path.exists(f"{F}/seed_summary.csv"):
    S = pd.read_csv(f"{F}/seed_summary.csv")
    S = S[(S.split_set == "original") & (S.bias == 1)]
    D["seeds"] = [dict(name=n, n=int(r["count"]), val=r.val_mean, mean=r["mean"], std=r["std"])
                  for m, n in [("erm", "ERM"), ("cons_lam1", "Mine, λ = 1")] for _, r in S[S.method == m].iterrows()]
    P = pd.read_csv(f"{F}/paired_bootstrap.csv")
    P = P[(P.split_set == "original") & (P.bias == 1) & (P.method == "cons_lam1")].sort_values("seed")
    D["pairs"] = [dict(seed=int(r.seed), d=r["diff"], lo=r.ci_lo, hi=r.ci_hi) for _, r in P.iterrows()]
    A = pd.read_csv(f"{F}/all_runs.csv")
    A = A[(A.split_set == "original") & (A.bias == 1)]
    D["runs"] = [dict(seed=int(s), erm=float(A[(A.method == "erm") & (A.seed == s)].test_auc.iloc[0]),
                      cons=float(A[(A.method == "cons_lam1") & (A.seed == s)].test_auc.iloc[0]))
                 for s in sorted(A.seed.unique()) if ((A.method == "cons_lam1") & (A.seed == s)).any() and ((A.method == "erm") & (A.seed == s)).any()]
if os.path.exists(f"{F}/subgroups.csv"):
    G = pd.read_csv(f"{F}/subgroups.csv")
    G = G[(G.split_set == "original") & (G.bias == 1) & G.method.isin(["erm", "cons_lam1"])]
    M = G.groupby(["artifact", "present", "method"]).auc.mean().unstack("method")
    N = G.groupby(["artifact", "present"]).n.mean()
    sub = []
    for art in ["ruler", "dark_corner", "hair", "gel_bubble"]:
        if (art, True) in M.index and (art, False) in M.index:
            sub.append(dict(art=nice[art], n_yes=int(N.loc[(art, True)]),
                            yes=dict(erm=M.loc[(art, True)]["erm"], cons=M.loc[(art, True)]["cons_lam1"]),
                            no=dict(erm=M.loc[(art, False)]["erm"], cons=M.loc[(art, False)]["cons_lam1"])))
    D["sub"] = sub
if os.path.exists(f"{F}/sensitivity.csv"):
    X = pd.read_csv(f"{F}/sensitivity.csv")
    D["sens_n"] = int(X.n.iloc[0])
    D["sens"] = [dict(art=nice.get(a, a), erm=float(X[(X.artifact == a) & (X.model == "ERM")].mean_dp.iloc[0]),
                      cons=float(X[(X.artifact == a) & (X.model == "Consistency")].mean_dp.iloc[0]),
                      ferm=float(X[(X.artifact == a) & (X.model == "ERM")].flip_rate.iloc[0]),
                      fcons=float(X[(X.artifact == a) & (X.model == "Consistency")].flip_rate.iloc[0])) for a in X.artifact.unique()]
if os.path.exists(f"{F}/demo_predictions.csv"):
    Y = pd.read_csv(f"{F}/demo_predictions.csv")
    D["demo"] = [dict(row=int(r.row), variant=r.variant, label=int(r.label), ERM=round(r.ERM, 4), Consistency=round(r.Consistency, 4)) for _, r in Y.iterrows()]
if os.path.exists("../paper/grouped_runs.json"):
    D["grouped"] = [dict(name=r["name"], val=r["val"], test=r["test"]) for r in json.load(open("../paper/grouped_runs.json"))["runs"]]
if os.path.exists("site_texts.json"):
    t = json.load(open("site_texts.json"))
    D["text"] = {k: v for k, v in t.items() if k != "epvt"}
    if "epvt" in t:
        D["epvt"] = t["epvt"]
s = open("index.html").read()
s = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda m: "/*DATA*/" + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + "/*END*/", s, flags=re.S)
open("index.html", "w").write(s)
print({k: (len(v) if isinstance(v, list) else "·") for k, v in D.items()})
