"""Bootstrap 95% CIs for the external-validation AUCs (Table 10).

Reads the saved scores only; no model or tool is re-run.
Input : casestudy_scores.pkl  (dict with keys df, y_true, scores)
Output: ci/external_auc_ci.csv and ci/external_auc_ci.txt next to the input folder.

Resampling: stratified (positives and negatives resampled separately), 10,000
resamples, seed 42, percentile intervals. The same resampled indices are used for
every method, so differences between methods are paired.
Subsets: "all20" = every peptide scored by the method; "9mer" = peptides that
NetMHCpan scored (NetMHCpan was run on 9-mers only, so unscored = NaN).
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PKL = sys.argv[1] if len(sys.argv) > 1 else \
    "/srv/jupyterlab/workspace/figs_new/casestudy_rerun/out/casestudy_scores.pkl"
OUT = os.path.join(os.path.dirname(os.path.dirname(PKL)), "ci")
os.makedirs(OUT, exist_ok=True)
N_BOOT, SEED = 10000, 42


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


with open(PKL, "rb") as f:
    d = pickle.load(f)
y = np.asarray(d["y_true"]).astype(int)
sc = {k: np.asarray(v, dtype=float) for k, v in d["scores"].items()}
print("methods in file:", list(sc))
print("y_true length:", len(y), " positives:", int(y.sum()))
for k, v in sc.items():
    print(f"  {k}: length {len(v)}, NaN {int(np.isnan(v).sum())}")
if any(len(v) != len(y) for v in sc.values()):
    sys.exit("Score arrays differ in length from y_true: stop and check how "
             "unscored peptides are stored (I will not guess).")


def find(sub):
    hits = [k for k in sc if sub.lower() in k.lower()]
    if len(hits) != 1:
        sys.exit(f"Cannot identify a single method matching '{sub}': {hits}")
    return hits[0]


M = {"Pep": find("Pep"), "Concat": find("Concat"), "Attn": find("Attn"),
     "NetMHCpan 4.2": find("NetMHC"), "MHCflurry 2.0": find("flurry")}
print("method mapping:", M)

ok_all = np.ones(len(y), bool)
ok_9 = ~np.isnan(sc[M["NetMHCpan 4.2"]])
print(f"9-mer subset (NetMHCpan scored): {int((ok_9 & (y == 1)).sum())} pos / "
      f"{int((ok_9 & (y == 0)).sum())} neg (expected 10 / 104)")

rng = np.random.default_rng(SEED)
rows, lines = [], []


def run(subset_name, ok, methods, pairs):
    idx_p = np.where(ok & (y == 1))[0]
    idx_n = np.where(ok & (y == 0))[0]
    boots = {m: np.empty(N_BOOT) for m in methods}
    for b in range(N_BOOT):
        ib = np.concatenate([rng.choice(idx_p, len(idx_p)),
                             rng.choice(idx_n, len(idx_n))])
        yb = y[ib]
        for m in methods:
            boots[m][b] = auc(yb, sc[M[m]][ib])
    lines.append(f"\n== {subset_name}: {len(idx_p)} positives / {len(idx_n)} decoys ==")
    for m in methods:
        full = auc(y[ok], sc[M[m]][ok])
        lo, hi = np.percentile(boots[m], [2.5, 97.5])
        rows.append(dict(subset=subset_name, comparison=m, estimate=full,
                         ci_low=lo, ci_high=hi))
        lines.append(f"{m:15s} AUC {full:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    for a, b2 in pairs:
        diff = boots[a] - boots[b2]
        full = auc(y[ok], sc[M[a]][ok]) - auc(y[ok], sc[M[b2]][ok])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        share = float((diff > 0).mean())
        rows.append(dict(subset=subset_name, comparison=f"{a} minus {b2}",
                         estimate=full, ci_low=lo, ci_high=hi))
        lines.append(f"{a} minus {b2}: {full:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                     f"  (share of resamples > 0: {share:.3f})")


run("all20", ok_all, ["Pep", "Concat", "Attn", "MHCflurry 2.0"],
    [("Concat", "MHCflurry 2.0"), ("Concat", "Attn")])
run("9mer", ok_9, ["Pep", "Concat", "Attn", "NetMHCpan 4.2", "MHCflurry 2.0"],
    [("Concat", "MHCflurry 2.0"), ("Concat", "NetMHCpan 4.2")])

pd.DataFrame(rows).to_csv(os.path.join(OUT, "external_auc_ci.csv"), index=False)
txt = "\n".join(lines)
with open(os.path.join(OUT, "external_auc_ci.txt"), "w") as f:
    f.write(txt + f"\n\nresamples={N_BOOT}, seed={SEED}, stratified percentile bootstrap\n")
print(txt)
print("\nWritten to", OUT)
