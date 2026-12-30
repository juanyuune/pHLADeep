"""All numbers for the all-seven-allele external validation, computed from saved files only.

Inputs  (paths via environment or defaults below)
  SCORES_CSV   casestudy_scores_all7.csv   (case_study_all7.py)
  OVERLAP_CSV  pair_overlap_printed.csv    (exact peptide-allele pairs found in the IEDB-derived data;
                                            copied from the printed output of pair_overlap_check.py)
  CI_CSV       external_auc_ci_all7.csv    (bootstrap_external_ci_all7.py)
  SENS_CSV     overlap_sensitivity_all7.csv(overlap_sensitivity_all7.py)
  SUPP_XLSX    Gurung supplement (variant names of the KRAS peptides)
`compute()` returns one dict; running the file writes all7_numbers.json.
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

H = os.path.dirname(os.path.abspath(__file__))
SCORES_CSV = os.environ.get("SCORES_CSV", "/mnt/user-data/uploads/9282e039-casestudy_scores_all7.csv")
OVERLAP_CSV = os.environ.get("OVERLAP_CSV", os.path.join(H, "pair_overlap_printed.csv"))
CI_CSV = os.environ.get("CI_CSV", os.path.join(H, "external_auc_ci_all7.csv"))
SENS_CSV = os.environ.get("SENS_CSV", os.path.join(H, "overlap_sensitivity_all7.csv"))
SUPP_XLSX = os.environ.get("SUPP_XLSX", "/mnt/user-data/uploads/662ccdbd-41587_2023_1945_MOESM5_ESM.xlsx")

CONC, ATTN, PEP, NETM, MHCF = "pHLADeep-Concat", "pHLADeep-Attn", "pHLADeep-Pep", "NetMHCpan 4.2", "MHCflurry 2.0"
ALLELES = ["HLA-A*01:01", "HLA-A*02:01", "HLA-A*03:01", "HLA-A*11:01", "HLA-B*07:02", "HLA-B*08:01", "HLA-B*35:01"]


def auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    n1 = y.sum()
    if n1 < 1 or n1 == len(y):
        return float("nan")
    r = rankdata(s)
    a = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    assert abs(a - roc_auc_score(y, s)) < 1e-9
    return float(a)


def kras_variants():
    import openpyxl
    wb = openpyxl.load_workbook(SUPP_XLSX, read_only=True)
    out = {}
    for sh in ("Targeted_Data", "Untargeted_Data_Neoantigens"):
        rows = list(wb[sh].iter_rows(values_only=True))
        h = rows[0]
        pi, ai, ni = h.index("Peptide"), h.index("Allele"), h.index("Neoantigen")
        for r in rows[1:]:
            if r[pi]:
                out[(str(r[pi]).strip(), "HLA-" + str(r[ai]).strip())] = str(r[ni]).strip()
    return out


def compute():
    df = pd.read_csv(SCORES_CSV)
    ov = pd.read_csv(OVERLAP_CSV)
    key = {(r.peptide, r.allele): r.same_allele_splits for r in ov.itertuples()}
    df["pair_in"] = [key.get((p, a), "") if l == 1 else "" for p, a, l in zip(df.peptide, df.allele, df.label)]
    y = df.label.values.astype(int)
    assert len(df) == 770 and y.sum() == 70
    nm_ok = ~df[NETM].isna().values
    N = {}

    def cell(mask, col):
        ok = mask & ~df[col].isna().values
        yy = y[ok]
        npos, nneg = int(yy.sum()), int((yy == 0).sum())
        return dict(auc=auc(yy, df[col].values[ok]) if npos >= 2 and nneg >= 1 else None, n_pos=npos, n_neg=nneg)

    allm = np.ones(len(df), bool)
    N["overall"] = {m: cell(allm, m) for m in (CONC, MHCF, NETM, ATTN, PEP)}
    N["by_length"] = {str(L): {m: cell((df.length == L).values, m) for m in (CONC, MHCF, NETM, ATTN, PEP)}
                      for L in (8, 9, 10, 11)}
    N["by_length"]["All"] = N["overall"]
    N["by_allele"] = {a: {m: cell((df.allele == a).values, m) for m in (CONC, MHCF, NETM, ATTN, PEP)} for a in ALLELES}
    N["two_alleles"] = {m: cell(df.allele.isin(["HLA-A*02:01", "HLA-A*03:01"]).values, m) for m in (CONC, MHCF, ATTN, PEP)}
    N["five_added"] = {m: cell(~df.allele.isin(["HLA-A*02:01", "HLA-A*03:01"]).values, m) for m in (CONC, MHCF, ATTN, PEP)}
    tr = df.pair_in.str.contains("train").values
    te = df.pair_in.str.contains("test").values
    N["overlap_counts"] = dict(n_train=int(tr.sum()), n_test=int(te.sum()),
                               n_train_9=int((tr & (df.length == 9)).sum()), n_train_10=int((tr & (df.length == 10)).sum()),
                               n_train_a1101=int((tr & (df.allele == "HLA-A*11:01")).sum()),
                               n_test_9=int((te & (df.length == 9)).sum()))
    keep_tr, keep_both = ~tr, ~(tr | te)
    N["sens"] = {
        "all": {m: cell(allm, m) for m in (CONC, MHCF, ATTN, PEP)},
        "no_train": {m: cell(keep_tr, m) for m in (CONC, MHCF, ATTN, PEP)},
        "no_train_test": {m: cell(keep_both, m) for m in (CONC, MHCF, ATTN, PEP)},
        "all_9": {m: cell(nm_ok, m) for m in (CONC, MHCF, NETM, ATTN, PEP)},
        "no_train_9": {m: cell(keep_tr & nm_ok, m) for m in (CONC, MHCF, NETM, ATTN, PEP)},
        "no_train_test_9": {m: cell(keep_both & nm_ok, m) for m in (CONC, MHCF, NETM, ATTN, PEP)},
    }
    N["sens_by_allele_no_train"] = {a: {m: cell(keep_tr & (df.allele == a).values, m) for m in (CONC, MHCF, ATTN, PEP)} for a in ALLELES}
    # consistency with the saved CI files
    ci = pd.read_csv(CI_CSV)
    sens = pd.read_csv(SENS_CSV)
    N["ci"] = {f"{r.subset}|{r.comparison}": dict(est=r.estimate, lo=r.ci_low, hi=r.ci_high) for r in ci.itertuples()}
    N["ci_sens"] = {f"{r.subset}|{r.comparison}": dict(est=r.estimate, lo=r.ci_low, hi=r.ci_high, n_pos=int(r.n_pos), n_neg=int(r.n_neg)) for r in sens.itertuples()}
    for sub, comp, col, mask in (("all70", "Concat", CONC, allm), ("all70", "MHCflurry 2.0", MHCF, allm),
                                 ("9mer", "NetMHCpan 4.2", NETM, nm_ok), ("9mer", "Concat", CONC, nm_ok)):
        c = cell(mask, col)["auc"]
        assert abs(c - N["ci"][f"{sub}|{comp}"]["est"]) < 1e-9, (sub, comp)
    assert abs(N["sens"]["no_train"][CONC]["auc"] - N["ci_sens"]["no-train-overlap, all lengths|Concat"]["est"]) < 1e-9
    # KRAS rows (10-mers and their 9-mers), A*03:01 and A*11:01
    var = kras_variants()
    kr = df[(df.label == 1) & df.peptide.str.startswith("VVVGA") | ((df.label == 1) & df.peptide.str.startswith("VVGA"))]
    kr = kr[kr.allele.isin(["HLA-A*03:01", "HLA-A*11:01"])].copy()
    kr["variant"] = [var.get((p, a), "") for p, a in zip(kr.peptide, kr.allele)]
    N["kras"] = kr[["peptide", "allele", "length", "variant", "pair_in", CONC, MHCF, NETM, ATTN, PEP]].to_dict("records")
    N["n_unique_peptides"] = int(df[df.label == 1].peptide.nunique())
    N["n_peptides_multi_allele"] = int((df[df.label == 1].groupby("peptide").size() > 1).sum())
    return N, df


if __name__ == "__main__":
    N, _ = compute()
    json.dump(N, open(os.path.join(H, "all7_numbers.json"), "w"), indent=1, default=float)
    print("overall", {m: (round(v["auc"], 4) if v["auc"] else None, v["n_pos"], v["n_neg"]) for m, v in N["overall"].items()})
    print("overlap counts", N["overlap_counts"], "unique pos peptides", N["n_unique_peptides"], "multi-allele", N["n_peptides_multi_allele"])
    print("kras rows", len(N["kras"]))
