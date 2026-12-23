#!/usr/bin/env python3
"""pHLADeep control experiments (written 2026-12-23).

Purpose
-------
Answers, on the existing embeddings and the existing split, the questions a referee
will ask about the allele-conditioning claim:
  concat          Peptide + real HLA pseudo-sequence (reproduction, same model as pHLADeep)
  pep_only        Peptide only, in this same PyTorch pipeline (removes the Keras/PyTorch confound)
  allele_only     Peptide rows set to zero, real HLA pseudo-sequence kept
  shuffled_allele Peptide + the pseudo-sequence of a randomly permuted allele (labels kept)
  onehot_allele   Peptide + ONE extra row holding a one-hot allele id (no pseudo-sequence)
For every variant and seed it reports pooled AUC, per-allele AUC, macro AUC, AUC on test
pairs whose peptide also occurs in training under another allele versus those that do not,
and sensitivity/specificity/MCC at a threshold chosen on a held-out validation part of the
TRAINING data (not on the test set).

Safety
------
* Reads the data folders only. Writes ONLY inside --out, which must not exist or must be empty.
* Never deletes or modifies anything.

Assumptions you must confirm (the repo does not contain the script that built the .npy files)
-------------------------------------------------------------------------------------------
1. Rows of <allele>/{pos,neg}_{train,test}.npy are in the same order as the sequences in
   data/<allele>/{pos,neg}_{train,test}.fasta. Use --verify_order 5 to test this by re-embedding
   the first rows with Ankh-Large (needs the `ankh` package).
2. Peptide embeddings are 9 x num_feature per peptide (as in import_data.py).
3. HLA pseudo-sequence embeddings are 34 x num_feature, one file per allele that starts with
   '<allele>.' in --hla_emb_dir (as in import_data.py).

Differences from the paper's training run (stated so numbers are not mixed up)
------------------------------------------------------------------------------
* 10% of each training allele/label group is held out as validation (only to set the threshold).
  The model is therefore trained on 90% of the training pairs.
* Several seeds are run and reported as mean and SD.
* Early stopping still follows the paper's rule (training loss, patience 10, max 20 epochs).
"""
import argparse, os, sys, json, math, time, pickle, csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_class_weight

ap = argparse.ArgumentParser()
ap.add_argument("--npy_root", required=True, help="folder with HLA-*/pos_train.npy etc.")
ap.add_argument("--fasta_root", required=True, help="repo data folder with HLA-*/pos_train.fasta etc.")
ap.add_argument("--hla_emb_dir", required=True)
ap.add_argument("--out", required=True, help="NEW folder; must not exist or be empty")
ap.add_argument("--variants", default="concat,pep_only,allele_only,shuffled_allele,onehot_allele")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--seed_start", type=int, default=0, help="first seed index (seeds used = seed_start .. seed_start+seeds-1)")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--filters", type=int, default=1024)
ap.add_argument("--hidden", type=int, default=500)
ap.add_argument("--windows", type=int, nargs="+", default=[2, 3, 5, 9])
ap.add_argument("--num_feature", type=int, default=1536)
ap.add_argument("--val_frac", type=float, default=0.10)
ap.add_argument("--verify_order", type=int, default=0, help="re-embed first K rows of one file and compare (needs ankh)")
args = ap.parse_args()

if os.path.exists(args.out) and os.listdir(args.out):
    sys.exit(f"--out {args.out} exists and is not empty; choose a new folder (nothing was written).")
os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
F = args.num_feature
VARIANTS = args.variants.split(",")
print(f"device={dev}  variants={VARIANTS}  seeds={args.seeds}", flush=True)


# ---------------------------------------------------------------- data
def to3d(arr):
    if arr.ndim == 5:
        arr = arr[:, 0, 0, :, :]
    if arr.ndim == 4:
        arr = arr[:, 0, :, :]
    assert arr.ndim == 3, arr.shape
    return arr.astype(np.float32)


def fasta_peps(path):
    """Peptides in the order assumed to match the .npy rows.
    Folder layout of the expanded data: <fasta_root>/<allele>/<kind>_<split>/<allele>_<PEPTIDE>.fasta, one file per peptide;
    order = sorted file names (get_dataset.py does sorted(os.listdir(...)); confirm with --verify_order).
    A single multi-sequence FASTA file is also accepted."""
    if os.path.isdir(path):
        names = sorted(f for f in os.listdir(path) if f.endswith(".fasta"))
        return [n[:-6].split("_", 1)[1] for n in names]
    return [l.strip() for l in open(path) if l.strip() and not l.startswith(">")]


alleles = sorted(d for d in os.listdir(args.npy_root)
                 if d.startswith("HLA-") and os.path.isdir(os.path.join(args.npy_root, d)))
print("alleles:", alleles, flush=True)
hla = []
for a in alleles:
    fn = [f for f in os.listdir(args.hla_emb_dir) if f.startswith(a + ".")]
    assert fn, f"no HLA embedding for {a}"
    e = np.array(pickle.load(open(os.path.join(args.hla_emb_dir, fn[0]), "rb")), dtype=np.float32)
    if e.ndim == 3 and e.shape[0] == 1:
        e = e[0]
    assert e.shape == (34, F), (a, e.shape)
    hla.append(e)
HLA = torch.tensor(np.stack(hla), dtype=torch.float32, device=dev)  # (A,34,F)


def load_split(split):
    X, A, Y, P = [], [], [], []
    for ai, a in enumerate(alleles):
        for lab, kind in ((1, "pos"), (0, "neg")):
            x = to3d(np.load(os.path.join(args.npy_root, a, f"{kind}_{split}.npy")))
            peps = fasta_peps(os.path.join(args.fasta_root, a, f"{kind}_{split}"))
            assert x.shape[1:] == (9, F), (a, kind, split, x.shape)
            assert len(peps) == len(x), f"{a} {kind}_{split}: {len(peps)} fasta vs {len(x)} npy rows"
            X.append(x); A += [ai] * len(x); Y += [lab] * len(x); P += peps
    return np.concatenate(X), np.array(A), np.array(Y), P


Xtr, Atr, Ytr, Ptr = load_split("train")
Xte, Ate, Yte, Pte = load_split("test")
print(f"train {Xtr.shape}  test {Xte.shape}", flush=True)

# peptide -> set of alleles it occurs under in TRAINING
tr_alleles = {}
for p, a in zip(Ptr, Atr):
    tr_alleles.setdefault(p, set()).add(int(a))
cross_flag = np.array([len(tr_alleles.get(p, set()) - {int(a)}) > 0 for p, a in zip(Pte, Ate)])
same_flag = np.array([int(a) in tr_alleles.get(p, set()) for p, a in zip(Pte, Ate)])
print(f"test pairs with peptide in training under ANOTHER allele: {cross_flag.sum()} / {len(cross_flag)} "
      f"({100*cross_flag.mean():.1f}%);  exact same-allele pairs in training: {same_flag.sum()}", flush=True)

if args.verify_order:
    import ankh
    model, tok = ankh.load_large_model(); model = model.to(dev).eval()
    a0 = alleles[0]; peps = fasta_peps(os.path.join(args.fasta_root, a0, "pos_train"))
    x0 = to3d(np.load(os.path.join(args.npy_root, a0, "pos_train.npy")))
    for k in range(args.verify_order):
        enc = tok.batch_encode_plus([list(peps[k])], add_special_tokens=True, padding=True,
                                    is_split_into_words=True, return_tensors="pt")
        with torch.no_grad():
            h = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).last_hidden_state
        e = h[0, 1:len(peps[k]) + 1].cpu().numpy()
        cos = float((e * x0[k]).sum() / (np.linalg.norm(e) * np.linalg.norm(x0[k])))
        print(f"verify_order {a0} pos_train row {k} {peps[k]}: cosine={cos:.5f}", flush=True)


# ---------------------------------------------------------------- model (same as scripts/mcnn_concat_torch.py)
class DeepScan(nn.Module):
    def __init__(self, nf, windows, filters, hidden):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(nf, filters, kernel_size=w) for w in windows])
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.cls = nn.Sequential(nn.Dropout(0.7), nn.Linear(filters * len(windows), hidden), nn.ReLU(), nn.Linear(hidden, 2))
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight); nn.init.constant_(m.bias, 0.1)

    def forward(self, x):  # (N, L, F)
        x = x.permute(0, 2, 1)
        return self.cls(torch.cat([self.pool(torch.relu(c(x))).squeeze(-1) for c in self.convs], 1))


def batch(X, A, A_shuf, idx, variant):
    xp = torch.tensor(X[idx], device=dev)
    if variant == "pep_only":
        return xp
    a = torch.tensor(A[idx], device=dev)
    if variant == "concat":
        return torch.cat([xp, HLA[a]], 1)
    if variant == "allele_only":
        return torch.cat([torch.zeros_like(xp), HLA[a]], 1)
    if variant == "shuffled_allele":
        return torch.cat([xp, HLA[torch.tensor(A_shuf[idx], device=dev)]], 1)
    if variant == "onehot_allele":
        row = torch.zeros(len(idx), 1, F, device=dev)
        row[torch.arange(len(idx), device=dev), 0, a] = 1.0
        return torch.cat([xp, row], 1)
    raise ValueError(variant)


def predict(model, X, A, A_shuf, idx, variant):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            out.append(torch.softmax(model(batch(X, A, A_shuf, idx[i:i + 256], variant)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def gmean_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(np.sqrt(tpr * (1 - fpr)))])


def at_threshold(y, s, t):
    p = (s >= t).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), mcc=(tp * tn - fp * fn) / d if d else 0.0)


# ---------------------------------------------------------------- run
rows, preds = [], []
te_idx = np.arange(len(Yte))
for variant in VARIANTS:
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        t0 = time.time()
        rng = np.random.default_rng(1000 + seed); torch.manual_seed(1000 + seed)
        # stratified validation hold-out by (allele,label)
        val = np.zeros(len(Ytr), bool)
        for a in range(len(alleles)):
            for lab in (0, 1):
                ix = np.where((Atr == a) & (Ytr == lab))[0]
                k = int(round(args.val_frac * len(ix)))
                if k:
                    val[rng.choice(ix, k, replace=False)] = True
        tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
        Atr_shuf = rng.permutation(Atr); Ate_shuf = rng.permutation(Ate)
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=Ytr[tr_idx])
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev))
        model = DeepScan(F, args.windows, args.filters, args.hidden).to(dev)
        opt = optim.Adam(model.parameters())
        best, bad, ep_run = float("inf"), 0, 0
        for ep in range(1, args.epochs + 1):
            model.train(); perm = rng.permutation(tr_idx); tot = 0.0
            for i in range(0, len(perm), args.batch_size):
                bi = perm[i:i + args.batch_size]
                opt.zero_grad()
                loss = crit(model(batch(Xtr, Atr, Atr_shuf, bi, variant)), torch.tensor(Ytr[bi], device=dev))
                loss.backward(); opt.step(); tot += loss.item() * len(bi)
            tot /= len(perm); ep_run = ep
            print(f"[{variant} s{seed}] epoch {ep:02d} loss={tot:.4f}", flush=True)
            if tot < best - 1e-4:
                best, bad = tot, 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
        sv = predict(model, Xtr, Atr, Atr_shuf, va_idx, variant)
        thr = gmean_threshold(Ytr[va_idx], sv)
        st = predict(model, Xte, Ate, Ate_shuf, te_idx, variant)
        r = dict(variant=variant, seed=seed, epochs_run=ep_run, val_threshold=thr,
                 auc_pooled=auc(Yte, st),
                 auc_cross_overlap=auc(Yte[cross_flag], st[cross_flag]),
                 auc_no_cross_overlap=auc(Yte[~cross_flag], st[~cross_flag]),
                 n_cross=int(cross_flag.sum()), n_no_cross=int((~cross_flag).sum()))
        r.update({f"{k}_at_valthr": v for k, v in at_threshold(Yte, st, thr).items()})
        per, ge95 = [], []
        for ai, a in enumerate(alleles):
            m = Ate == ai; v = auc(Yte[m], st[m]); r[f"auc_{a}"] = v; per.append(v)
            if (Yte[m] == 1).sum() >= 95: ge95.append(v)
        r["macro_auc_all"] = float(np.nanmean(per)); r["macro_auc_ge95pos"] = float(np.nanmean(ge95))
        rows.append(r)
        for p, a, y, s, c in zip(Pte, Ate, Yte, st, cross_flag):
            preds.append((variant, seed, alleles[a], p, int(y), f"{s:.6f}", int(c)))
        print(f"[{variant} s{seed}] AUC={r['auc_pooled']:.4f} macro11={r['macro_auc_all']:.4f} "
              f"cross={r['auc_cross_overlap']:.4f} nocross={r['auc_no_cross_overlap']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        # write after every run so a crash loses nothing
        with open(os.path.join(args.out, "results_per_run.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for x in rows for k in x}, key=lambda k: (k not in ("variant", "seed"), k)))
            w.writeheader(); w.writerows(rows)
        with open(os.path.join(args.out, "test_predictions.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["variant", "seed", "allele", "peptide", "label", "score", "peptide_in_train_other_allele"]); w.writerows(preds)

# ---------------------------------------------------------------- summary (mean +- SD over seeds)
summ = {}
for v in VARIANTS:
    rr = [r for r in rows if r["variant"] == v]
    summ[v] = {k: (float(np.nanmean([r[k] for r in rr])), float(np.nanstd([r[k] for r in rr], ddof=1)) if len(rr) > 1 else None)
               for k in ("auc_pooled", "macro_auc_all", "macro_auc_ge95pos", "auc_cross_overlap", "auc_no_cross_overlap",
                         "mcc_at_valthr", "sens_at_valthr", "spec_at_valthr")}
json.dump(dict(args=vars(args), alleles=alleles, n_test=int(len(Yte)), n_test_cross_overlap=int(cross_flag.sum()),
               n_same_allele_pairs_in_train=int(same_flag.sum()), summary=summ),
          open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1), flush=True)
print("done ->", args.out, flush=True)
