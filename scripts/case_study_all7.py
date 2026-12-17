"""External validation on ALL alleles that Gurung et al. share with the pHLADeep 11-allele training set.

Why this file exists
    case_study_ms.py scored only HLA-A*02:01 and HLA-A*03:01 (hard-coded TRAINED_ALLELES). The Gurung
    supplement also holds pairs for A*01:01, A*11:01, B*07:02, B*08:01 and B*35:01, which are in the
    training set too. This script scores all seven. Same models, same embeddings, same decoy recipe
    (10 random decoys per positive, length-matched per allele), same scoring of NetMHCpan and MHCflurry
    as case_study_ms.py. Only the allele filter changes.

Safety
    * Nothing under the pHLADeep workspace (HLA1) is written, changed or deleted. HLA1 is only READ
      (weights, HLA embeddings, pseudo-sequences, the Gurung supplement).
    * The output folder must be outside HLA1; the script refuses to run otherwise.
    * No Python bytecode is written (sys.dont_write_bytecode).
    * No threshold-dependent metric is computed (the old script chose a Youden threshold on the
      external set). Scores only; AUCs are printed for checking.

Rows 1..220 reproduce the two-allele set (A*02:01, A*03:01). If ORIG_DATASET points to the earlier
casestudy_dataset.csv, those rows are taken from it unchanged; otherwise they are regenerated with
seed 42 exactly as before. Decoys for the five added alleles use a separate generator (seed 4242),
so the original 200 decoys are not altered.

Outputs (in OUT_DIR)
    casestudy_dataset_all7.csv, casestudy_scores.pkl (same keys as before: df, y_true, scores),
    casestudy_scores_all7.csv, run_info.txt
"""
import os, sys, glob, hashlib, platform, random, pickle, subprocess, tempfile, math, warnings, gc
sys.dont_write_bytecode = True
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- configuration
WORKSPACE = os.environ.get("PHLADEEP_WORKSPACE", "/srv/jupyterlab/workspace/HLA1")
HERE      = os.path.dirname(os.path.abspath(__file__))
OUT_DIR   = os.environ.get("ALL7_OUT_DIR", os.path.join(HERE, "all7_out"))
ORIG_DATASET = os.environ.get("ORIG_DATASET", "")          # optional: earlier casestudy_dataset.csv
HLA_PSEQ_DIR = os.environ.get("HLA_PSEQ_DIR", os.path.join(WORKSPACE, "hla", "hla_pseudoseq"))
HLA_EMB_DIR  = os.environ.get("HLA_EMB_DIR",  os.path.join(WORKSPACE, "hla", "hla_embeddings_ankh"))
NETMHCPAN    = os.environ.get("NETMHCPAN",    os.path.join(WORKSPACE, "tools", "netMHCpan-4.2", "netMHCpan"))
SUPP_XLSX    = os.environ.get("SUPP_XLSX", "")

MY_ALLELES = {"A*01:01", "A*02:01", "A*03:01", "A*11:01", "A*24:02",
              "B*07:02", "B*08:01", "B*35:01", "B*40:01", "B*51:01", "B*57:01"}
TWO_ALLELES = {"HLA-A*02:01", "HLA-A*03:01"}
DECOY_RATIO = 10
SEED_BASE, SEED_NEW = 42, 4242
AAs = list("ACDEFGHIKLMNPQRSTVWY")

ANKH_DIM, PEP_LEN, HLA_LEN = 1536, 9, 34
NUM_FILTER, NUM_HIDDEN, WIN_SIZES, NUM_CLASS = 1024, 500, [2, 3, 5, 9], 2
_ws = str(WIN_SIZES)
_wn = f"model_ankh_{ANKH_DIM}dim_{NUM_FILTER}f_{NUM_HIDDEN}h_{_ws}"
WEIGHTS_A = os.path.join(WORKSPACE, "results", "stratA",        _wn + ".weights.h5")
WEIGHTS_B = os.path.join(WORKSPACE, "results", "stratB_concat", _wn + ".pt")
WEIGHTS_C = os.path.join(WORKSPACE, "results", "stratC",        _wn + ".pt")

# AUCs reported in the manuscript for the two-allele set (used only for a printed consistency check)
EXPECTED_TWO = {"pHLADeep-Concat": 0.9070, "pHLADeep-Attn": 0.8947,
                "pHLADeep-Pep": 0.7272, "MHCflurry 2.0": 0.9938}
TOL = 0.0015


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def find_supp():
    if SUPP_XLSX:
        return SUPP_XLSX if os.path.isfile(SUPP_XLSX) else ""
    fn = "*41587_2023_1945_MOESM5*.xlsx"
    parent = os.path.dirname(WORKSPACE.rstrip("/"))
    pats = [os.path.join(WORKSPACE, "case_study", fn), os.path.join(WORKSPACE, fn),
            os.path.join(HERE, fn), os.path.join(HERE, "*", fn), os.path.join(HERE, "*", "*", fn),
            os.path.join(parent, fn), os.path.join(parent, "figs_new", fn),
            os.path.join(parent, "figs_new", "*", fn), os.path.join(parent, "figs_new", "*", "*", fn)]
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return ""


def hla_candidates(directory, allele_str):
    tag = allele_str.replace("HLA-", "").replace("*", "").replace(":", "")
    return tag, [os.path.join(directory, f"{tag}.pkl"), os.path.join(directory, f"HLA-{tag}.pkl"),
                 os.path.join(directory, f"{tag}.ankh"), os.path.join(directory, f"HLA-{tag}.ankh")]


# ----------------------------------------------------------------------------- pre-flight (no heavy imports yet)
print("== Pre-flight checks ==")
problems = []
if _inside(OUT_DIR, WORKSPACE):
    sys.exit(f"STOP: output folder {OUT_DIR} is inside {WORKSPACE}. Choose a folder outside HLA1 "
             f"(set ALL7_OUT_DIR). Nothing was run.")
SUPP_XLSX = find_supp()
print(f"workspace (read only): {WORKSPACE}")
print(f"output folder        : {OUT_DIR}")
print(f"Gurung supplement    : {SUPP_XLSX or 'NOT FOUND'}")
if not SUPP_XLSX:
    problems.append("Gurung supplement (…MOESM5_ESM.xlsx) not found: set SUPP_XLSX=/full/path/file.xlsx")
if not os.path.isfile(WEIGHTS_B):
    problems.append(f"pHLADeep (Concat) weights not found: {WEIGHTS_B}")
for name, w in (("Pep", WEIGHTS_A), ("Attn", WEIGHTS_C)):
    print(f"weights {name:5s}: {'found' if os.path.isfile(w) else 'MISSING (that ablation will be skipped)'}")
need_alleles = sorted("HLA-" + a for a in ["A*01:01", "A*02:01", "A*03:01", "A*11:01", "B*07:02", "B*08:01", "B*35:01"])
for a in need_alleles:
    tag, emb_c = hla_candidates(HLA_EMB_DIR, a)
    ps = os.path.join(HLA_PSEQ_DIR, f"{tag}.txt")
    if not (any(os.path.exists(p) for p in emb_c) or os.path.exists(ps)):
        problems.append(f"no HLA embedding or pseudo-sequence for {a} (looked in {HLA_EMB_DIR} and {HLA_PSEQ_DIR})")
print(f"NetMHCpan 4.2        : {'found' if os.path.isfile(NETMHCPAN) else 'not found (will be skipped)'}")
if ORIG_DATASET and not os.path.isfile(ORIG_DATASET):
    problems.append(f"ORIG_DATASET set but not found: {ORIG_DATASET}")
if problems:
    print("\nSTOP. Fix these first (nothing heavy was loaded, nothing written):")
    for p in problems:
        print("  -", p)
    sys.exit(1)
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------------- heavy imports
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import torch
import torch.nn as nn
import torch.nn.functional as F
import openpyxl
from sklearn.metrics import roc_auc_score
import tensorflow as tf
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass
import ankh

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {DEVICE}")

# ----------------------------------------------------------------------------- positives
print("\n== Gurung 2024 supplement: unique peptide-allele pairs for the 11 pHLADeep alleles ==")
wb = openpyxl.load_workbook(SUPP_XLSX, read_only=True)
seen, positives = set(), []


def _add(pep, allele, length, neoag, source):
    if not (pep and allele):
        return
    pep, allele = str(pep).strip(), str(allele).strip()
    if (pep, allele) in seen or allele not in MY_ALLELES:
        return
    seen.add((pep, allele))
    positives.append({"peptide": pep, "allele": f"HLA-{allele}",
                      "length": int(length) if length else len(pep),
                      "neoantigen": neoag, "label": 1, "source": source})


for sheet, src in (("Targeted_Data", "targeted_MS"), ("Untargeted_Data_Neoantigens", "untargeted_MS")):
    rows = list(wb[sheet].iter_rows(values_only=True))
    h = rows[0]
    pi, ai, li, ni = h.index("Peptide"), h.index("Allele"), h.index("peptide_length"), h.index("Neoantigen")
    for r in rows[1:]:
        _add(r[pi], r[ai], r[li], r[ni], src)

print(f"positives: {len(positives)}")
print("by allele:", dict(Counter(p["allele"] for p in positives)))
print("by length:", dict(sorted(Counter(p["length"] for p in positives).items())))
if len(positives) != 70:
    print(f"WARNING: expected 70 pairs (earlier log); got {len(positives)}. Check the supplement file.")
pos_all = {p["peptide"] for p in positives}


def make_decoys(pos_list, rng, exclude):
    out = []
    by_allele = {}
    for p in pos_list:
        by_allele.setdefault(p["allele"], []).append(p)
    for allele, lst in by_allele.items():
        need = len(lst) * DECOY_RATIO
        ld = Counter(p["length"] for p in lst)
        added = attempts = 0
        while added < need and attempts < need * 300:
            attempts += 1
            L = rng.choices(list(ld.keys()), weights=list(ld.values()))[0]
            pep = "".join(rng.choices(AAs, k=L))
            if pep not in exclude:
                out.append({"peptide": pep, "allele": allele, "length": L, "label": 0, "source": "random_decoy"})
                added += 1
    return out


# base rows: the original two-allele set (unchanged)
pos_two = [p for p in positives if p["allele"] in TWO_ALLELES]
if ORIG_DATASET:
    base = pd.read_csv(ORIG_DATASET)
    base = base[["peptide", "allele", "length", "label", "source"]].copy()
    chk = {(r.peptide, r.allele) for r in base.itertuples() if r.label == 1}
    mine = {(p["peptide"], p["allele"]) for p in pos_two}
    if chk != mine:
        sys.exit("STOP: positives in ORIG_DATASET differ from the supplement's A*02:01/A*03:01 pairs. "
                 f"only in file: {sorted(chk - mine)[:5]}, only in supplement: {sorted(mine - chk)[:5]}")
    print(f"\nbase rows taken unchanged from {ORIG_DATASET}: {len(base)} rows")
else:
    random.seed(SEED_BASE)
    np.random.seed(SEED_BASE)
    neg_two = make_decoys(pos_two, random, {p["peptide"] for p in pos_two})
    base = pd.DataFrame(pos_two + neg_two).sample(frac=1, random_state=SEED_BASE).reset_index(drop=True)
    base = base[["peptide", "allele", "length", "label", "source"]]
    print(f"\nbase rows regenerated with seed {SEED_BASE} (original file not given): {len(base)} rows")

pos_new = [p for p in positives if p["allele"] not in TWO_ALLELES]
neg_new = make_decoys(pos_new, random.Random(SEED_NEW), pos_all)
new = pd.DataFrame(pos_new + neg_new)[["peptide", "allele", "length", "label", "source"]]
df = pd.concat([base, new], ignore_index=True)
df["is_two_allele_set"] = df["allele"].isin(TWO_ALLELES)
df.to_csv(os.path.join(OUT_DIR, "casestudy_dataset_all7.csv"), index=False)
y_true = df["label"].values.astype(int)
print(f"total rows: {len(df)} ({int(y_true.sum())} positives / {int((y_true == 0).sum())} decoys)")
print("positives by allele:", dict(df[df.label == 1].groupby("allele").size()))
print("rows by length (pos/decoy):",
      {int(L): (int(((df.length == L) & (df.label == 1)).sum()), int(((df.length == L) & (df.label == 0)).sum()))
       for L in sorted(df.length.unique())})

# ----------------------------------------------------------------------------- embeddings (identical to case_study_ms.py)
_mdl = _tok = None


def get_ankh():
    global _mdl, _tok
    if _mdl is None:
        print("loading Ankh-Large ...")
        _mdl, _tok = ankh.load_large_model()
        _mdl = _mdl.to(DEVICE).eval()
    return _mdl, _tok


def embed_one(seq, target_len):
    m, tok = get_ankh()
    enc = tok.batch_encode_plus([list(seq)], add_special_tokens=True, padding=True,
                                is_split_into_words=True, return_tensors="pt")
    with torch.no_grad():
        h = m(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE),
              output_hidden_states=True).last_hidden_state
    emb = h[0, 1:len(seq) + 1].cpu().numpy().astype(np.float32)      # first row dropped, as in training
    if emb.shape[0] < target_len:
        emb = np.vstack([emb, np.zeros((target_len - emb.shape[0], ANKH_DIM), np.float32)])
    else:
        emb = emb[:target_len]
    return emb


def load_hla_emb(allele_str):
    tag, cands = hla_candidates(HLA_EMB_DIR, allele_str)
    for p in cands:
        if os.path.exists(p):
            with open(p, "rb") as f:
                arr = np.array(pickle.load(f), dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim == 2:
                if arr.shape[0] < HLA_LEN:
                    arr = np.vstack([arr, np.zeros((HLA_LEN - arr.shape[0], ANKH_DIM), np.float32)])
                return arr[:HLA_LEN]
    print(f"  [note] no stored embedding for {allele_str}; embedding its pseudo-sequence now")
    with open(os.path.join(HLA_PSEQ_DIR, f"{tag}.txt")) as f:
        return embed_one(f.read().strip(), HLA_LEN)


print("\n== Embedding peptides (once; reused by the three pHLADeep models) ==")
X_pep = []
for i, s in enumerate(df["peptide"].tolist()):
    X_pep.append(embed_one(s, PEP_LEN))
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(df)}")
X_pep = np.array(X_pep, dtype=np.float32)
hla_cache = {a: load_hla_emb(a) for a in sorted(set(df["allele"]))}
X_hla = np.array([hla_cache[a] for a in df["allele"]], dtype=np.float32)
print(f"peptide tensor {X_pep.shape}, HLA tensor {X_hla.shape}")
_mdl = _tok = None
gc.collect()
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- model definitions (copied from case_study_ms.py)
class DeepScanCS_PT(nn.Module):                      # pHLADeep (Concat)
    def __init__(self, feat_dim, win_sizes=WIN_SIZES, num_filter=NUM_FILTER, num_hidden=NUM_HIDDEN,
                 num_class=NUM_CLASS, dropout=0.7):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(feat_dim, num_filter, kernel_size=w, padding=0) for w in win_sizes])
        self.pools = nn.ModuleList([nn.AdaptiveMaxPool1d(1) for _ in win_sizes])
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(num_filter * len(win_sizes), num_hidden),
                                        nn.ReLU(), nn.Linear(num_hidden, num_class))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        branches = [pool(torch.relu(conv(x))).squeeze(-1) for conv, pool in zip(self.convs, self.pools)]
        return self.softmax(self.classifier(torch.cat(branches, dim=1)))


MAXSEQ, CNN_DIM, ATTN_DIM = 9, 256, 256


class PeptideHLACrossAttention(nn.Module):
    def __init__(self, d_model, num_heads=8, dropout=0.1, attn_dim=ATTN_DIM):
        super().__init__()
        assert attn_dim % num_heads == 0
        self.num_heads, self.d_head, self.attn_dim = num_heads, attn_dim // num_heads, attn_dim
        self.W_q = nn.Linear(d_model, attn_dim, bias=False)
        self.W_k = nn.Linear(d_model, attn_dim, bias=False)
        self.W_v = nn.Linear(d_model, attn_dim, bias=False)
        self.W_o = nn.Linear(attn_dim, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale = math.sqrt(self.d_head)

    def forward(self, peptide, hla):
        B = peptide.size(0)

        def split_heads(x, n):
            return x.view(B, n, self.num_heads, self.d_head).transpose(1, 2)
        Q, K, V = split_heads(self.W_q(peptide), MAXSEQ), split_heads(self.W_k(hla), HLA_LEN), split_heads(self.W_v(hla), HLA_LEN)
        w = self.attn_drop(F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / self.scale, dim=-1))
        ctx = torch.matmul(w, V).transpose(1, 2).contiguous().view(B, MAXSEQ, self.attn_dim)
        return self.layer_norm(peptide + self.W_o(ctx)), w


class PositionAttention(nn.Module):
    def __init__(self, num_positions=9):
        super().__init__()
        self.score = nn.Linear(num_positions, num_positions, bias=True)

    def forward(self, x):
        return x * F.softmax(self.score(x.mean(dim=-1)), dim=-1).unsqueeze(-1)


class DeepScanCrossAttn(nn.Module):                  # pHLADeep-Attn
    def __init__(self, maxseq=MAXSEQ, emb_dim=ANKH_DIM, window_sizes=WIN_SIZES, num_filters=NUM_FILTER,
                 num_hidden=NUM_HIDDEN, num_heads=8, attn_dropout=0.1):
        super().__init__()
        self.cross_attn = PeptideHLACrossAttention(emb_dim, num_heads, attn_dropout, ATTN_DIM)
        self.pos_attn = PositionAttention(maxseq)
        self.proj_cnn = nn.Linear(emb_dim, CNN_DIM)
        self.convs = nn.ModuleList([nn.Conv2d(1, num_filters, kernel_size=(1, ws), padding=0) for ws in window_sizes])
        self.pools = nn.ModuleList([nn.AdaptiveMaxPool2d((1, 1)) for _ in window_sizes])
        self.dropout = nn.Dropout(0.7)
        self.fc1 = nn.Linear(num_filters * len(window_sizes), num_hidden)
        self.fc2 = nn.Linear(num_hidden, NUM_CLASS)

    def forward(self, peptide, hla):
        x, _ = self.cross_attn(peptide, hla)
        x = self.proj_cnn(self.pos_attn(x)).unsqueeze(1)
        outs = [pool(F.relu(conv(x))).view(x.size(0), -1) for conv, pool in zip(self.convs, self.pools)]
        return self.fc2(F.relu(self.fc1(self.dropout(torch.cat(outs, dim=1)))))


def _load_state(model, path):
    state = torch.load(path, map_location=DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    return model.eval()


scores = {}
print("\n== pHLADeep (Concat) ==")
mb = _load_state(DeepScanCS_PT(ANKH_DIM).to(DEVICE), WEIGHTS_B)
X_cat = np.concatenate([X_pep, X_hla], axis=1)
out = []
with torch.no_grad():
    for i in range(0, len(X_cat), 256):
        xb = torch.tensor(X_cat[i:i + 256], dtype=torch.float32).to(DEVICE).permute(0, 2, 1)
        out.append(mb(xb)[:, 1].cpu().numpy())
scores["pHLADeep-Concat"] = np.concatenate(out)
del mb, X_cat, out
gc.collect()

if os.path.isfile(WEIGHTS_C):
    print("== pHLADeep-Attn ==")
    mc = _load_state(DeepScanCrossAttn().to(DEVICE), WEIGHTS_C)
    out = []
    with torch.no_grad():
        for i in range(0, len(X_pep), 256):
            pb = torch.tensor(X_pep[i:i + 256], dtype=torch.float32).to(DEVICE)
            hb = torch.tensor(X_hla[i:i + 256], dtype=torch.float32).to(DEVICE)
            out.append(F.softmax(mc(pb, hb), dim=-1)[:, 1].cpu().numpy())
    scores["pHLADeep-Attn"] = np.concatenate(out)
    del mc
    gc.collect()
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

if os.path.isfile(WEIGHTS_A):
    print("== pHLADeep-Pep (Keras) ==")
    from tensorflow.keras import layers, Model as KModel

    class DeepScanCS_TF(KModel):
        def __init__(self, maxseq, num_feat):
            super().__init__()
            self.window_sizes = WIN_SIZES
            self.conv2d, self.maxpool, self.flatten = [], [], []
            for ws in WIN_SIZES:
                self.conv2d.append(layers.Conv2D(NUM_FILTER, (1, ws), activation=tf.nn.relu, padding="valid",
                                                 bias_initializer=tf.constant_initializer(0.1),
                                                 kernel_initializer=tf.keras.initializers.GlorotUniform()))
                self.maxpool.append(layers.MaxPooling2D(pool_size=(1, maxseq - ws + 1), strides=(1, maxseq), padding="valid"))
                self.flatten.append(layers.Flatten())
            self.dropout = layers.Dropout(rate=0.7)
            self.fc1 = layers.Dense(NUM_HIDDEN, activation=tf.nn.relu,
                                    bias_initializer=tf.constant_initializer(0.1),
                                    kernel_initializer=tf.keras.initializers.GlorotUniform())
            self.fc2 = layers.Dense(NUM_CLASS, activation="softmax",
                                    kernel_regularizer=tf.keras.regularizers.l2(1e-3))

        def call(self, x, training=False):
            parts = [self.flatten[i](self.maxpool[i](self.conv2d[i](x))) for i in range(len(self.window_sizes))]
            return self.fc2(self.fc1(self.dropout(layers.Concatenate()(parts), training=training)))

    ma = DeepScanCS_TF(PEP_LEN, ANKH_DIM)
    _ = ma(tf.zeros((1, 1, PEP_LEN, ANKH_DIM), dtype=tf.float32), training=False)
    ma.load_weights(WEIGHTS_A)
    X_in = X_pep[:, np.newaxis, :, :]
    pr = [ma(tf.constant(X_in[i:i + 256], dtype=tf.float32), training=False).numpy() for i in range(0, len(X_in), 256)]
    scores["pHLADeep-Pep"] = np.concatenate(pr, axis=0)[:, 1]
    del ma, X_in
    tf.keras.backend.clear_session()
    gc.collect()
del X_pep, X_hla
gc.collect()


# ----------------------------------------------------------------------------- baselines (copied from case_study_ms.py)
def _parse_netmhc_text(text, scores_arr, allele, n_sub):
    header = rank_col = id_col = None
    parsed = 0
    rank_tokens = {"%Rank_EL", "EL-rank", "EL_rank", "Rank_EL", "%Rank", "EL_%Rank"}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-"):
            continue
        cols = s.split()
        if header is None:
            if any(c in rank_tokens for c in cols):
                header = cols
                for ci, h in enumerate(header):
                    if h in rank_tokens:
                        rank_col = ci
                    if h in ("Identity", "ID", "Peptide_id", "Name"):
                        id_col = ci
                continue
            continue
        try:
            int(cols[0])
        except (ValueError, IndexError):
            continue
        if len(cols) <= max(rank_col, id_col or 0):
            continue
        try:
            rank_el = float(cols[rank_col])
            raw = cols[id_col] if id_col is not None else None
            if raw is None or not str(raw).startswith("row"):
                raw = next((c for c in cols if str(c).startswith("row")), None)
            if raw is None:
                continue
            scores_arr[int(str(raw)[3:])] = 1.0 - rank_el / 100.0
            parsed += 1
        except Exception:
            continue
    print(f"  {allele}: parsed {parsed}/{n_sub}")


if os.path.isfile(NETMHCPAN):
    print("\n== NetMHCpan 4.2 (9-mers only) ==")
    sc = np.full(len(df), np.nan)
    for allele in df["allele"].unique():
        sub = df[df["allele"] == allele]
        rows9 = [ri for ri in sub.index if len(df.at[ri, "peptide"]) == 9]
        if len(rows9) != len(sub):
            print(f"  {allele}: skipping {len(sub) - len(rows9)} non-9-mer peptides")
        if not rows9:
            continue
        fpath = xlsout = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False, dir="/tmp") as f:
                for ri in rows9:
                    f.write(f">row{ri}\n{df.at[ri, 'peptide']}\n")
                fpath = f.name
            fd, xlsout = tempfile.mkstemp(suffix=".xls", dir="/tmp")
            os.close(fd)
            res = subprocess.run([NETMHCPAN, "-a", allele.replace("*", ""), "-f", fpath, "-BA", "-xls", "-xlsfile", xlsout],
                                 capture_output=True, text=True, timeout=600)
            if res.returncode != 0:
                print(f"  netMHCpan error for {allele}: {res.stderr[:300]}")
                continue
            text = open(xlsout).read() if os.path.getsize(xlsout) > 0 else res.stdout
            _parse_netmhc_text(text, sc, allele, len(sub))
        finally:
            for p in (fpath, xlsout):
                if p and os.path.isfile(p):
                    os.unlink(p)
    print(f"  scored {int((~np.isnan(sc)).sum())}/{len(df)}")
    if not np.isnan(sc).all():
        scores["NetMHCpan 4.2"] = sc

mhc_info = "mhcflurry: not installed"
try:
    import mhcflurry
    from mhcflurry import Class1AffinityPredictor
    print("\n== MHCflurry ==")
    predictor = Class1AffinityPredictor.load()
    mhc_info = f"mhcflurry package {getattr(mhcflurry, '__version__', '?')}"
    try:                                                    # verify this function exists in your version
        from mhcflurry.downloads import get_default_class1_models_dir
        mhc_info += f"; default Class1 affinity models dir: {get_default_class1_models_dir()}"
    except Exception as e:
        mhc_info += f"; models dir not determined ({type(e).__name__})"
    print(" ", mhc_info)
    sc = np.full(len(df), np.nan)
    for allele in df["allele"].unique():
        sub = df[df["allele"] == allele]
        ok = [(ri, p) for ri, p in zip(sub.index, sub["peptide"]) if 8 <= len(p) <= 11]
        if not ok:
            continue
        idx, peps = [a for a, _ in ok], [b for _, b in ok]
        try:
            res = predictor.predict(peptides=peps, alleles=[allele] * len(peps))
            nm = res.astype(float) if isinstance(res, np.ndarray) else np.asarray(res, dtype=float)
            s = np.clip(1.0 - np.log(np.clip(nm, 1.0, 50000.0)) / np.log(50000.0), 0.0, 1.0)
            for j, ri in enumerate(idx):
                sc[ri] = s[j]
            print(f"  {allele}: scored {len(idx)}/{len(sub)}")
        except Exception as e:
            print(f"  {allele}: error: {e}")
    if not np.isnan(sc).all():
        scores["MHCflurry 2.0"] = sc
except ImportError:
    print("\nMHCflurry not installed: skipped")
except Exception as e:
    print(f"\nMHCflurry could not be loaded: {e}")

# ----------------------------------------------------------------------------- save
with open(os.path.join(OUT_DIR, "casestudy_scores.pkl"), "wb") as f:
    pickle.dump({"df": df, "y_true": y_true, "scores": scores}, f)
out_csv = df.copy()
for k, v in scores.items():
    out_csv[k] = v
out_csv.to_csv(os.path.join(OUT_DIR, "casestudy_scores_all7.csv"), index=False)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


info = [f"python {platform.python_version()}", f"torch {torch.__version__}", f"tensorflow {tf.__version__}",
        f"ankh {getattr(ankh, '__version__', 'version not exposed')}", mhc_info,
        f"workspace (read only): {WORKSPACE}", f"supplement: {SUPP_XLSX}  sha256 {sha(SUPP_XLSX)}"]
for n, w in (("Concat", WEIGHTS_B), ("Attn", WEIGHTS_C), ("Pep", WEIGHTS_A)):
    if os.path.isfile(w):
        info.append(f"weights {n}: {w}  size {os.path.getsize(w)}  sha256 {sha(w)}")
info.append(f"base rows from: {ORIG_DATASET or 'regenerated with seed 42'}; new-allele decoy seed {SEED_NEW}")
open(os.path.join(OUT_DIR, "run_info.txt"), "w").write("\n".join(info) + "\n")

# ----------------------------------------------------------------------------- printed check (no thresholds)
print("\n== AUC check (printed only; analysis comes next) ==")


def auc_of(mask, v):
    m = mask & ~np.isnan(v)
    y = y_true[m]
    return roc_auc_score(y, v[m]) if 0 < y.sum() < len(y) else float("nan"), int(y.sum()), int((y == 0).sum())


two = df["is_two_allele_set"].values
print(f"{'method':18s} {'two-allele AUC':>15s} {'expected':>9s}  {'all seven AUC':>14s}  (pos/neg scored in all-seven)")
for m, v in scores.items():
    a2, _, _ = auc_of(two, v)
    a7, p7, n7 = auc_of(np.ones(len(df), bool), v)
    exp = EXPECTED_TWO.get(m)
    flag = "" if exp is None else ("  OK" if abs(a2 - exp) <= TOL else "  DIFFERS from manuscript value: stop and check")
    print(f"{m:18s} {a2:15.4f} {('%.4f' % exp) if exp else '   n/a':>9s}  {a7:14.4f}  ({p7}/{n7}){flag}")
print(f"\nAll outputs in {OUT_DIR}")
