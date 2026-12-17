"""Bootstrap 95% CIs for the all-seven-allele external validation (reads saved scores only).

Input : casestudy_scores.pkl written by case_study_all7.py (keys df, y_true, scores)
Output: external_auc_ci_all7.csv / .txt next to the input file's folder (or OUT_DIR argument)

Resampling: stratified (positives and decoys resampled separately), 10,000 resamples, seed 42,
percentile intervals, the same resampled indices for every method (differences are paired).
Subsets: "all70" = every peptide (NetMHCpan not included: it scored 9-mers only);
         "9mer"  = peptides NetMHCpan scored (33 positives / 350 decoys), all five methods.
Differences are written as first-minus-second.
Resampling is over peptides: it does not account for peptides shared between alleles
(several peptides appear under more than one allele), so intervals are approximate.
"""
import os, pickle, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PKL = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(PKL))
os.makedirs(OUT, exist_ok=True)
N_BOOT, SEED = 10000, 42


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


d = pickle.load(open(PKL, "rb"))
y = np.asarray(d["y_true"]).astype(int)
sc = {k: np.asarray(v, float) for k, v in d["scores"].items()}
M = {"Pep": "pHLADeep-Pep", "Concat": "pHLADeep-Concat", "Attn": "pHLADeep-Attn",
     "NetMHCpan 4.2": "NetMHCpan 4.2", "MHCflurry 2.0": "MHCflurry 2.0"}
assert all(v in sc for v in M.values()), list(sc)
assert all(len(v) == len(y) for v in sc.values())
ok_all = np.ones(len(y), bool)
ok_9 = ~np.isnan(sc[M["NetMHCpan 4.2"]])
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
        rows.append(dict(subset=name, comparison=m, estimate=full, ci_low=lo, ci_high=hi))
        lines.append(f"{m:15s} AUC {full:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    for a, b2 in pairs:
        diff = boots[a] - boots[b2]
        full = auc(y[ok], sc[M[a]][ok]) - auc(y[ok], sc[M[b2]][ok])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(subset=name, comparison=f"{a} minus {b2}", estimate=full, ci_low=lo, ci_high=hi))
        lines.append(f"{a} minus {b2}: {full:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                     f"  (share of resamples > 0: {(diff > 0).mean():.3f})")


run("all70", ok_all, ["Pep", "Concat", "Attn", "MHCflurry 2.0"],
    [("Concat", "MHCflurry 2.0"), ("Concat", "Attn"), ("Concat", "Pep")])
run("9mer", ok_9, ["Pep", "Concat", "Attn", "NetMHCpan 4.2", "MHCflurry 2.0"],
    [("Concat", "MHCflurry 2.0"), ("Concat", "NetMHCpan 4.2"), ("Concat", "Attn")])
pd.DataFrame(rows).to_csv(os.path.join(OUT, "external_auc_ci_all7.csv"), index=False)
txt = "\n".join(lines) + f"\n\nresamples={N_BOOT}, seed={SEED}, stratified percentile bootstrap, paired indices\n"
open(os.path.join(OUT, "external_auc_ci_all7.txt"), "w").write(txt)
print(txt)
