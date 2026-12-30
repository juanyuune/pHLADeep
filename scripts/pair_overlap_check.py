"""Read-only check: which external rows also occur in the IEDB-derived pHLADeep data?

For every row of casestudy_dataset_all7.csv (70 positives, 700 decoys) it asks:
  * is the scored sequence present for the SAME allele, and in which split (pos_train, neg_train,
    pos_test, neg_test)?  -> exact peptide-allele pair overlap (leakage into training/test)
  * is the scored sequence present for ANOTHER of the 11 alleles?  -> sequence-level overlap
The scored sequence is the peptide itself for 9-mers and residues 2-10 for 10- and 11-mers (the
model input, Section 2.5). 8-mers are skipped: the model sees residues 2-8 plus the end token,
which cannot be matched to a 9-mer file.

Safety: only os.path.exists() calls on file names under the data folder; nothing in HLA1 is opened,
changed or written. The output file must be outside HLA1 (the script refuses otherwise).

Usage (one line):
  python pair_overlap_check.py
Environment overrides: DATA_ROOT, DATASET, OUT
"""
import os, sys
import pandas as pd

sys.dont_write_bytecode = True
BASE = "/srv/jupyterlab/workspace"
DATA_ROOT = os.environ.get("DATA_ROOT", f"{BASE}/HLA1/data/expanded")
DATASET = os.environ.get("DATASET", f"{BASE}/figs_new/all7_out/casestudy_dataset_all7.csv")
OUT = os.environ.get("OUT", f"{BASE}/figs_new/all7_out/pair_overlap.csv")
SPLITS = ["pos_train", "neg_train", "pos_test", "neg_test"]

hla_root = os.path.realpath(os.path.join(DATA_ROOT, "..", ".."))
if os.path.realpath(OUT).startswith(hla_root + os.sep):
    sys.exit(f"STOP: output {OUT} is inside {hla_root}. Nothing was run.")
if not os.path.isdir(DATA_ROOT):
    sys.exit(f"STOP: data folder not found: {DATA_ROOT}")
if not os.path.isfile(DATASET):
    sys.exit(f"STOP: dataset not found: {DATASET}")

tags = sorted(d[4:] for d in os.listdir(DATA_ROOT) if d.startswith("HLA-") and os.path.isdir(os.path.join(DATA_ROOT, d)))
print(f"alleles found in data: {tags}")
df = pd.read_csv(DATASET)


def tag_of(a):
    return a.replace("HLA-", "").replace("*", "").replace(":", "")


def present(tag, split, seq):
    return os.path.exists(os.path.join(DATA_ROOT, f"HLA-{tag}", split, f"HLA-{tag}_{seq}.fasta"))


rows = []
for r in df.itertuples():
    seq = r.peptide if r.length == 9 else (r.peptide[1:10] if r.length >= 10 else "")
    own = tag_of(r.allele)
    same, other = [], []
    if seq:
        same = [s for s in SPLITS if present(own, s, seq)]
        for t in tags:
            if t == own:
                continue
            other += [f"{t}:{s}" for s in SPLITS if present(t, s, seq)]
    rows.append(dict(peptide=r.peptide, allele=r.allele, length=r.length, label=r.label,
                     scored_seq=seq or "(8-mer, not matchable)",
                     same_allele_splits=";".join(same), other_allele_hits=";".join(other)))
out = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
out.to_csv(OUT, index=False)

print("\n== Positives (label 1) ==")
pos = out[out.label == 1]
for L, g in pos.groupby("length"):
    print(f"{L}-mer: n={len(g)}  same-allele pair in train: "
          f"{int(g.same_allele_splits.str.contains('train').sum())}  in test: "
          f"{int(g.same_allele_splits.str.contains('test').sum())}  other-allele sequence: "
          f"{int((g.other_allele_hits != '').sum())}")
print(f"ALL: n={len(pos)}  pair in train: {int(pos.same_allele_splits.str.contains('train').sum())}"
      f"  pair in test: {int(pos.same_allele_splits.str.contains('test').sum())}"
      f"  other-allele only: {int(((pos.same_allele_splits == '') & (pos.other_allele_hits != '')).sum())}"
      f"  not found anywhere: {int(((pos.same_allele_splits == '') & (pos.other_allele_hits == '') & (pos.length >= 9)).sum())}")
print("\nPositives whose exact peptide-allele pair is in the data:")
print(pos[pos.same_allele_splits != ""][["peptide", "allele", "length", "same_allele_splits"]].to_string(index=False))
neg = out[out.label == 0]
print(f"\n== Decoys (label 0) == n={len(neg)}  same-allele pair in data: "
      f"{int((neg.same_allele_splits != '').sum())}  other-allele sequence: {int((neg.other_allele_hits != '').sum())}")
print(f"\nWritten: {OUT}")
