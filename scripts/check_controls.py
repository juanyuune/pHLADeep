#!/usr/bin/env python3
"""Read-only check of the control results (2026-12-23). Reads CSVs, writes nothing.
usage: python3 check_controls.py <controls_full dir> <controls_shuffled_rerun dir>
1) exact per-run pooled/macro/MCC for every shuffled_allele run (mean/SD over trained runs)
2) within-allele AUC on test pairs whose peptide is / is not in training under another allele,
   per variant, averaged over seeds, with the number of positives and negatives in each cell."""
import sys, csv, collections, statistics as st
import numpy as np
from sklearn.metrics import roc_auc_score
d1, d2 = sys.argv[1], sys.argv[2]
runs = []
for d in (d1, d2):
    runs += [(d, r) for r in csv.DictReader(open(f"{d}/results_per_run.csv"))]
print("== per-run, shuffled_allele ==")
tr = []
for d, r in runs:
    if r["variant"] != "shuffled_allele": continue
    ok = abs(float(r["auc_pooled"]) - 0.5) > 1e-6
    print(f'seed {r["seed"]}: pooled={float(r["auc_pooled"]):.4f} macro={float(r["macro_auc_all"]):.4f} MCC={float(r["mcc_at_valthr"]):.3f} epochs={r["epochs_run"]} trained={ok}')
    if ok: tr.append(r)
for k in ("auc_pooled", "macro_auc_all", "mcc_at_valthr"):
    v = [float(r[k]) for r in tr]; print(f"trained n={len(v)} {k}: mean={st.mean(v):.4f} SD={st.stdev(v):.4f}")
print("\n== within-allele AUC by cross-allele-overlap flag ==")
acc = collections.defaultdict(lambda: collections.defaultdict(list))
cnt = {}
for d in (d1, d2):
    for row in csv.DictReader(open(f"{d}/test_predictions.csv")):
        k = (row["variant"], row["seed"], row["allele"], row["peptide_in_train_other_allele"])
        acc[k]["y"].append(int(row["label"])); acc[k]["s"].append(float(row["score"]))
res = collections.defaultdict(lambda: collections.defaultdict(list))
for (v, seed, al, fl), z in acc.items():
    y, s = np.array(z["y"]), np.array(z["s"])
    cnt[(al, fl)] = (int(y.sum()), int((1 - y).sum()))
    if 0 < y.sum() < len(y) and abs(s.max() - s.min()) > 0:
        res[(v, fl)][al].append(roc_auc_score(y, s))
for v in sorted({k[0] for k in res}):
    for fl in ("1", "0"):
        per = {a: np.mean(x) for a, x in res[(v, fl)].items()}
        big = [a for a in per if min(cnt[(a, fl)]) >= 20]
        print(f'{v:16s} cross={fl}: alleles with >=20 pos and >=20 neg in this cell: {len(big)}; macro within-allele AUC={np.mean([per[a] for a in big]):.4f}' if big else f"{v} cross={fl}: no allele with enough pairs")
print("\npositives/negatives per allele and flag (cross=1: peptide also in training under another allele):")
for (al, fl), (p, n) in sorted(cnt.items()): print(al, fl, "pos", p, "neg", n)
