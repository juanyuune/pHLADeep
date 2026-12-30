"""Sensitivity analysis: external AUCs after removing positives whose exact peptide-allele pair
(scored sequence = residues 2-10 for 10-/11-mers) also occurs in the IEDB-derived data.

Inputs : casestudy_scores.pkl (case_study_all7.py)  and  pair_overlap.csv (pair_overlap_check.py)
         pair_overlap.csv needs columns peptide, allele, label, same_allele_splits.
Output : overlap_sensitivity_all7.txt/.csv in OUT (argument 3, default next to the pkl)
Decoys are all kept (none matched the data). AUC does not depend on the positive:decoy ratio
in expectation, so the ratio is left as it is.
Bootstrap: stratified percentile, 10,000 resamples, seed 42, paired across methods (as in
bootstrap_external_ci_all7.py). Resampling is over rows; peptides shared between alleles are not
treated as clusters, so intervals are approximate.
"""
import os, pickle, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PKL, OV = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(PKL))
os.makedirs(OUT, exist_ok=True)
N_BOOT, SEED = 10000, 42


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


d = pickle.load(open(PKL, "rb"))
df = d["df"].reset_index(drop=True)
y = np.asarray(d["y_true"]).astype(int)
sc = {k: np.asarray(v, float) for k, v in d["scores"].items()}
ov = pd.read_csv(OV).fillna("")
key = {(r.peptide, r.allele): r.same_allele_splits for r in ov.itertuples() if r.label == 1}
splits = np.array([key.get((p, a), "") for p, a in zip(df.peptide, df.allele)])
in_train = np.array(["train" in s for s in splits])
in_test = np.array(["test" in s for s in splits])
assert (y[in_train | in_test] == 1).all()
print(f"positives with pair in training: {int(in_train.sum())}; in test split: {int(in_test.sum())}")

M = {"Pep": "pHLADeep-Pep", "Concat": "pHLADeep-Concat", "Attn": "pHLADeep-Attn",
     "NetMHCpan 4.2": "NetMHCpan 4.2", "MHCflurry 2.0": "MHCflurry 2.0"}
rng = np.random.default_rng(SEED)
rows, lines = [], []


def run(name, ok, methods, pairs):
    ip, inn = np.where(ok & (y == 1))[0], np.where(ok & (y == 0))[0]
    boots = {m: np.empty(N_BOOT) for m in methods}
    for b in range(N_BOOT):
        ib = np.concatenate([rng.choice(ip, len(ip)), rng.choice(inn, len(inn))])
        for m in methods:
            boots[m][b] = auc(y[ib], sc[M[m]][ib])
    lines.append(f"\n== {name}: {len(ip)} positives / {len(inn)} decoys ==")
    for m in methods:
        full = auc(y[ok], sc[M[m]][ok])
        lo, hi = np.percentile(boots[m], [2.5, 97.5])
        rows.append(dict(subset=name, comparison=m, n_pos=len(ip), n_neg=len(inn), estimate=full, ci_low=lo, ci_high=hi))
        lines.append(f"{m:15s} AUC {full:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    for a, b2 in pairs:
        diff = boots[a] - boots[b2]
        full = auc(y[ok], sc[M[a]][ok]) - auc(y[ok], sc[M[b2]][ok])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(subset=name, comparison=f"{a} minus {b2}", n_pos=len(ip), n_neg=len(inn), estimate=full, ci_low=lo, ci_high=hi))
        lines.append(f"{a} minus {b2}: {full:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")


nm = ~np.isnan(sc[M["NetMHCpan 4.2"]])
keep_tr = ~in_train
keep_both = ~(in_train | in_test)
P_all = [("Concat", "MHCflurry 2.0"), ("Concat", "Attn")]
P_9 = [("Concat", "MHCflurry 2.0"), ("Concat", "NetMHCpan 4.2")]
run("no-train-overlap, all lengths", keep_tr, ["Pep", "Concat", "Attn", "MHCflurry 2.0"], P_all)
run("no-train-overlap, 9-mers (NetMHCpan-scored)", keep_tr & nm, ["Pep", "Concat", "Attn", "NetMHCpan 4.2", "MHCflurry 2.0"], P_9)
run("no-train-or-test-overlap, all lengths", keep_both, ["Pep", "Concat", "Attn", "MHCflurry 2.0"], P_all)
run("no-train-or-test-overlap, 9-mers (NetMHCpan-scored)", keep_both & nm, ["Pep", "Concat", "Attn", "NetMHCpan 4.2", "MHCflurry 2.0"], P_9)

lines.append("\n== Per allele after removing training-overlap positives (point estimates) ==")
for a in sorted(df.allele.unique()):
    ok = keep_tr & (df.allele == a).values
    ip, inn = int((ok & (y == 1)).sum()), int((ok & (y == 0)).sum())
    cells = []
    for m in ["Concat", "Attn", "Pep", "MHCflurry 2.0"]:
        cells.append(f"{m} {auc(y[ok], sc[M[m]][ok]):.4f}" if ip >= 2 else f"{m} n/a")
    lines.append(f"{a}: {ip} pos / {inn} decoys  " + "  ".join(cells))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "overlap_sensitivity_all7.csv"), index=False)
txt = "\n".join(lines) + f"\n\nresamples={N_BOOT}, seed={SEED}\n"
open(os.path.join(OUT, "overlap_sensitivity_all7.txt"), "w").write(txt)
print(txt)
