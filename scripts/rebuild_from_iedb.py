#!/usr/bin/env python3
"""Rebuild the positive/negative 9-mer sets of ONE allele from a raw IEDB export (written 2026-12-23).

What it does
  1. Reads the raw IEDB CSV you exported (never modified).
  2. Finds the peptide-sequence column and the outcome column BY HEADER SEARCH. If it cannot
     decide, it prints every header and stops. Override with --pep_col / --outcome_col.
  3. Keeps linear peptides of exactly 9 residues from the 20 standard amino acids.
  4. Labels each row positive or negative from the outcome text (--pos_words / --neg_words,
     case-insensitive substring match; defaults are listed below and printed so you can check them).
  5. Unique peptides only; peptides that carry BOTH labels are reported and dropped.
  6. Writes (into a NEW --out folder only):  <tag>_pos.fasta, <tag>_neg.fasta, counts.json,
     outcome_values.csv (every distinct outcome string and how it was labelled), dropped_rows.csv.
  7. Optionally (--existing_fasta_dir, read-only) compares with the peptides currently in the repo
     files for that allele: how many of the current positives / negatives occur in your raw export.

What it does NOT do: it does not split train/test (a design decision for you and Prof. Ou),
it does not modify any existing data, and it does not invent which IEDB rows are 'quantitative' or 'qualitative'.
Record the export date, the exact IEDB filters you ticked, and the IEDB release in the manuscript.
"""
import argparse, csv, json, os, re, sys, collections

ap = argparse.ArgumentParser()
ap.add_argument("--iedb_csv", required=True)
ap.add_argument("--allele_tag", required=True, help="e.g. HLA-B4001 (used in FASTA headers, repo convention >HLA-B4001_PEPTIDE)")
ap.add_argument("--out", required=True, help="NEW folder; must not exist or be empty")
ap.add_argument("--pep_col"); ap.add_argument("--outcome_col")
ap.add_argument("--pos_words", default="positive")
ap.add_argument("--neg_words", default="negative")
ap.add_argument("--delimiter", default=",")
ap.add_argument("--header_row", type=int, default=0, help="0-based index of the header line (IEDB exports can have a group-header line above it)")
ap.add_argument("--existing_fasta_dir", help="repo data/<allele>/ folder, read-only, for the overlap report")
a = ap.parse_args()

if os.path.exists(a.out) and os.listdir(a.out):
    sys.exit("--out exists and is not empty; choose a NEW folder. Nothing written.")
os.makedirs(a.out, exist_ok=True)

with open(a.iedb_csv, newline="", encoding="utf-8-sig", errors="replace") as f:
    rows = list(csv.reader(f, delimiter=a.delimiter))
hdr = [h.strip() for h in rows[a.header_row]]
data = rows[a.header_row + 1:]
print(f"{len(data)} data rows; {len(hdr)} columns")
print("HEADERS:", hdr)


def pick(explicit, candidates, what):
    if explicit:
        if explicit not in hdr:
            sys.exit(f"--{what} '{explicit}' not in headers (printed above)")
        return hdr.index(explicit)
    hits = [i for i, h in enumerate(hdr) if any(c in h.lower() for c in candidates)]
    if len(hits) == 1:
        print(f"{what}: using column '{hdr[hits[0]]}' (auto-detected)")
        return hits[0]
    sys.exit(f"Cannot decide the {what} column automatically ({len(hits)} candidates: {[hdr[i] for i in hits]}). "
             f"Re-run with --{what} '<exact header>'. Header row printed above; if the headers look like a "
             f"two-line header, try --header_row 1.")


ip = pick(a.pep_col, ["sequence", "peptide"], "pep_col")
io = pick(a.outcome_col, ["qualitative", "outcome", "measurement", "assay result"], "outcome_col")

AA = set("ACDEFGHIKLMNPQRSTVWY")
pos_w = [w.strip().lower() for w in a.pos_words.split("|")]
neg_w = [w.strip().lower() for w in a.neg_words.split("|")]
print("positive if outcome contains any of:", pos_w, "| negative if contains any of:", neg_w)

outcome_counts = collections.Counter(); outcome_label = {}
lab = collections.defaultdict(set); dropped = []
for r in data:
    if len(r) <= max(ip, io):
        dropped.append(("short_row", "", "")); continue
    pep, out = r[ip].strip().upper(), r[io].strip()
    outcome_counts[out] += 1
    if len(pep) != 9 or not set(pep) <= AA:
        dropped.append(("not_9mer_standard_AA", pep, out)); continue
    o = out.lower()
    # negative checked first so 'positive-low' style strings are not silently called positive: report both hits
    isp, isn = any(w in o for w in pos_w), any(w in o for w in neg_w)
    if isp and isn:
        dropped.append(("ambiguous_outcome", pep, out)); outcome_label[out] = "AMBIGUOUS(dropped)"; continue
    if isp: lab[pep].add(1); outcome_label[out] = "positive"
    elif isn: lab[pep].add(0); outcome_label[out] = "negative"
    else: dropped.append(("outcome_not_matched", pep, out)); outcome_label.setdefault(out, "UNMATCHED(dropped)")

both = sorted(p for p, s in lab.items() if len(s) == 2)
pos = sorted(p for p, s in lab.items() if s == {1})
neg = sorted(p for p, s in lab.items() if s == {0})
for p in both: dropped.append(("both_labels", p, ""))

for name, peps in (("pos", pos), ("neg", neg)):
    with open(os.path.join(a.out, f"{a.allele_tag}_{name}.fasta"), "w") as f:
        f.writelines(f">{a.allele_tag}_{p}\n{p}\n" for p in peps)
with open(os.path.join(a.out, "outcome_values.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["outcome_string", "rows", "assigned"])
    for k, v in outcome_counts.most_common(): w.writerow([k, v, outcome_label.get(k, "n/a (row dropped earlier)")])
with open(os.path.join(a.out, "dropped_rows.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["reason", "peptide", "outcome"]); w.writerows(dropped)

rep = dict(iedb_csv=os.path.basename(a.iedb_csv), allele_tag=a.allele_tag, raw_rows=len(data),
           unique_pos_9mers=len(pos), unique_neg_9mers=len(neg), peptides_with_both_labels_dropped=len(both),
           neg_per_pos=(len(neg) / len(pos)) if pos else None, pos_words=pos_w, neg_words=neg_w)
if a.existing_fasta_dir:
    def rd(name):
        """<existing_fasta_dir>/<name> is either one multi-sequence FASTA file, or a folder with one
        file per peptide named <allele>_<PEPTIDE>.fasta (the layout used for the embeddings)."""
        p = os.path.join(a.existing_fasta_dir, name)
        if os.path.isdir(p):
            return [f[:-6].split("_", 1)[1] for f in os.listdir(p) if f.endswith(".fasta")]
        p += ".fasta"
        return [l.strip() for l in open(p) if l.strip() and not l.startswith(">")] if os.path.exists(p) else []
    ex = {k: set(sum([rd(f"{k}_{s}") for s in ("train", "test")], [])) for k in ("pos", "neg")}
    assert all(ex.values()), "no existing peptides found under --existing_fasta_dir; check the path"
    rep["existing_repo_peptides"] = {k: len(v) for k, v in ex.items()}
    rep["existing_pos_found_in_raw_pos"] = len(ex["pos"] & set(pos))
    rep["existing_pos_found_in_raw_neg"] = len(ex["pos"] & set(neg))
    rep["existing_neg_found_in_raw_neg"] = len(ex["neg"] & set(neg))
    rep["existing_neg_found_in_raw_pos"] = len(ex["neg"] & set(pos))
    rep["existing_neg_not_in_raw_export_at_all"] = len(ex["neg"] - set(pos) - set(neg) - set(both))
json.dump(rep, open(os.path.join(a.out, "counts.json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
print("outcome strings and how they were labelled -> outcome_values.csv (CHECK THIS FILE before using the sets)")
