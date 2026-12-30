# pHLADeep

**pHLADeep: Protein Language Model-Based HLA Class I Binding Prediction with External Validation on MS-Confirmed Cancer Neoepitopes**

Juan Peter Timothy Yuune<sup>1</sup>, Van The Le<sup>2</sup>, Dinh-Quy Nguyen<sup>1</sup>, Duc-Loc Nguyen<sup>1</sup>, Yu-Yen Ou<sup>1,2</sup>*

<sup>1</sup> Department of Computer Science and Engineering, Yuan Ze University, Chung-Li 32003, Taiwan  
<sup>2</sup> Graduate Program in Biomedical Informatics, Yuan Ze University, Chung-Li 32003, Taiwan  
*Corresponding author: yien@saturn.yzu.edu.tw

---

## Overview

pHLADeep is a deep learning framework for HLA class I peptide–MHC binding prediction. It uses per-residue embeddings from **Ankh-Large** — a protein language model (PLM) pre-trained on ~250 million protein sequences — as input to a multi-scale convolutional neural network (MCNN). Four PLMs and three allele-conditioning strategies were systematically evaluated; **pHLADeep-Concat** was identified as the best-performing configuration.

---

## Model Variants

| Variant | Input | Strategy |
|---|---|---|
| pHLADeep-Pep | Peptide embedding only (9 × 1536) | Peptide-only |
| **pHLADeep-Concat** | Peptide + HLA pseudo-sequence concatenated (43 × 1536) | **Best** |
| pHLADeep-Attn | Peptide–HLA cross-attention (9 × 1536) | Cross-attention |

All three variants share the same MCNN backbone: four parallel Conv1d branches with kernel widths {2, 3, 5, 9}, 1,024 filters each, global adaptive max-pooling, 4,096-dim concat → Dropout(0.7) → FC(500) → FC(2, softmax).

---

## Results

### Held-out benchmark (11 alleles, 15,948 test pairs)

| Method | AUC | Sensitivity | Specificity | MCC |
|---|---|---|---|---|
| **pHLADeep-Concat** | **0.9585** | **0.8848** | **0.8971** | **0.7351** |
| MHCflurry 2.0 | 0.9413 | 0.8682 | 0.8998 | 0.7145 |
| pHLADeep-Attn | 0.9381 | 0.8686 | 0.8708 | 0.6922 |
| NetMHCpan 4.2 | 0.9284 | 0.8351 | 0.8988 | 0.6712 |
| pHLADeep-Pep | 0.9152 | 0.8486 | 0.8623 | 0.6590 |

Sensitivity, specificity and MCC are computed for every method at its own G-mean-optimal threshold on the test set, so these threshold-dependent values are optimistic; AUC does not depend on a threshold.

### External validation — MS-confirmed cancer neoepitopes (Gurung et al., *Nature Biotechnology* 2024, 42(7):1107–1117; 20 positives against 200 random decoys)

| Method | AUC |
|---|---|
| MHCflurry 2.0 | 0.9938 |
| NetMHCpan 4.2 | 0.9875 (9-mers only) |
| **pHLADeep-Concat** | **0.9070** |
| pHLADeep-Attn | 0.8947 |
| pHLADeep-Pep | 0.7272 |

pHLADeep-Concat achieves AUC = 0.9070 without any HLA-specific pre-training or fine-tuning, trained on 11 alleles only. On 9-mer neoepitopes specifically it reaches AUC = 0.9760, within 0.77 percentage points of MHCflurry 2.0 (0.9837).

---

## Dataset

- **Source:** IEDB binding assay data (IEDB accessed in October 2026; 9-mer, linear peptides, human). Per-allele FASTA files are in `data/`; see `data/README_data.md`.
- **Size:** 79,693 peptide–HLA pairs across 11 alleles
- **Split:** 80:20 stratified per allele (train: 63,745 / test: 15,948)
- **Class imbalance:** corrected via inverse-frequency loss weighting (no undersampling or SMOTE)

**HLA alleles covered** (supertypes after Sidney et al., 2008, *BMC Immunol.* 9:1; HLA-B\*08:01 is not assigned to a supertype in that classification):

| Allele | Supertype | Total pairs |
|---|---|---|
| HLA-A\*01:01 | A01 | 9,325 |
| HLA-A\*02:01 | A02 | 11,345 |
| HLA-A\*03:01 | A03 | 5,306 |
| HLA-A\*11:01 | A03 | 9,623 |
| HLA-A\*24:02 | A24 | 11,553 |
| HLA-B\*07:02 | B07 | 16,771 |
| HLA-B\*08:01 | B08\* | 2,262 |
| HLA-B\*35:01 | B07 | 10,387 |
| HLA-B\*40:01† | B44 | 363 |
| HLA-B\*51:01† | B07 | 660 |
| HLA-B\*57:01 | B58 | 2,098 |

†Low-data alleles (<1,000 examples); retained for pooled training. \*Not assigned to a supertype.

---

## Repository Structure

```
pHLADeep/
├── data/                        # per-allele FASTA files (train/test, positive/negative); see data/README_data.md
├── scripts/
│   ├── get_emb_ankh.py              # Ankh embeddings for peptides
│   ├── get_emb_hla_pseudo_ankh.py   # Ankh embeddings for HLA pseudo-sequences (34 × 1536)
│   ├── import_data.py               # Data loader: Strategy A (peptide only) and B (Concat)
│   ├── import_data_hla.py           # Data loader: per-sample allele fusion (ESM-2)
│   ├── mcnn.py                      # pHLADeep-Pep (TensorFlow/Keras)
│   ├── mcnn_concat_torch.py         # pHLADeep-Concat (PyTorch)
│   ├── mcnn_attn_torch.py           # pHLADeep-Attn: cross-attention + MCNN (PyTorch)
│   ├── benchmark_netmhc.py          # Benchmark vs. NetMHCpan 4.2 and MHCflurry 2.0
│   ├── case_study_ms.py             # External validation on the Gurung et al. neoepitopes
│   ├── stratified_auc.py            # Length- and allele-stratified AUC
│   ├── controls_phladeep.py         # Allele-input controls (peptide only, allele only, one-hot, shuffled allele)
│   ├── check_controls.py            # Summaries of the control runs (read-only)
│   └── rebuild_from_iedb.py         # Rebuild one allele's 9-mer sets from a raw IEDB export
├── requirements.txt
└── CITATION.cff
```

## What is and is not in this repository

Included: the per-allele FASTA data splits and all scripts. **Not included:** trained weights, precomputed embeddings, the HLA pseudo-sequence file, the Gurung et al. supplementary spreadsheet, and the NetMHCpan 4.2 and MHCflurry 2.0 installations. The paper's numbers therefore cannot be regenerated from this repository alone; the scripts show how they were produced.

## Requirements

Python 3.11. Install with `pip install -r requirements.txt`. The pinned versions are those installed in the authors' environment on 14 Dec 2026 (recorded after the experiments, so they may differ from those present when each result was first generated). A GPU is needed for Ankh-Large embedding and for training in practice. NetMHCpan 4.2 and MHCflurry must be installed separately for benchmarking. The paper's "MHCflurry 2.0" results were produced with MHCflurry package 2.3.14 and model release 2.3.0 (presentation and affinity predictors); `requirements.txt` pins the package.

## Usage

Run all commands from the repository root. Paths below are examples; replace them with your own.

### Step 1 — HLA pseudo-sequence embeddings

```bash
python scripts/get_emb_hla_pseudo_ankh.py \
    --csv  /path/to/hla_pseudosequences.csv \
    --out  /path/to/hla_embeddings_ankh
```

Output: one `.npy` file per allele, shape `(34, 1536)`. The pseudo-sequence CSV is not included here.

### Step 2 — Peptide embeddings

```bash
python scripts/get_emb_ankh.py \
    -in  /path/to/fasta_directory \
    -out /path/to/peptide_embeddings_ankh
```

### Step 3 — Train pHLADeep-Concat

```bash
python scripts/mcnn_concat_torch.py \
    --data_path   /path/to/embeddings \
    --hla_emb_dir /path/to/hla_embeddings_ankh \
    --output      /path/to/results \
    --plm_name    ankh \
    --num_feature 1536 \
    --epochs      20 \
    --filters     1024 \
    --hidden      500
```

### Step 4 — Train pHLADeep-Attn

```bash
python scripts/mcnn_attn_torch.py \
    --data_path   /path/to/embeddings \
    --hla_emb_dir /path/to/hla_embeddings_ankh \
    --output      /path/to/results \
    --mode        independent \
    --plm_name    ankh \
    --num_feature 1536 \
    --window_sizes 2 3 5 9 \
    --epochs      20 \
    --filters     1024 \
    --hidden      500
```

`scripts/mcnn.py` trains pHLADeep-Pep (TensorFlow). It also offers SMOTE, ADASYN and random oversampling as options; the paper uses inverse-frequency class weights only (the default).

### Step 5 — Benchmark

```bash
python scripts/benchmark_netmhc.py \
    --data_path   /path/to/embeddings \
    --results_dir /path/to/results \
    --output      /path/to/benchmark_output
```

Add `--skip_netmhcpan` or `--skip_mhcflurry` if a tool is not installed. On this benchmark MHCflurry 2.0 is scored with its presentation score and NetMHCpan 4.2 with its percentile rank.

### Step 6 — External validation

`scripts/case_study_ms.py` reads its inputs from a workspace folder. Set the environment variable `PHLADEEP_WORKSPACE` to the folder that holds `hla/`, `results/`, `case_study/` and `tools/` (default: the current directory). Then:

```bash
python scripts/case_study_ms.py
python scripts/stratified_auc.py results/casestudy_ms/casestudy_scores.pkl
```

For the external set, MHCflurry 2.0 binding affinities (nM) are converted to scores as 1 − ln(affinity)/ln(50,000), clipped to 1–50,000 nM.

### Step 7 — Allele-input controls

`scripts/controls_phladeep.py` trains pHLADeep (Concat) and four control variants (peptide only, allele only, one-hot allele, shuffled allele) with the same network and hyperparameters, on 90% of the training pairs, and chooses the MCC threshold on the held-out 10%. It reads the per-peptide embeddings, the per-peptide FASTA folders (to recover the peptide of each row) and the HLA pseudo-sequence embeddings, and writes only to a new `--out` folder.

```bash
python scripts/controls_phladeep.py \
    --npy_root /path/to/peptide_embeddings_npy \
    --fasta_root /path/to/per_peptide_fasta \
    --hla_emb_dir /path/to/hla_pseudo_embeddings \
    --out /path/to/new_output_folder --seeds 3 --verify_order 5
python scripts/check_controls.py /path/to/new_output_folder /path/to/other_run_folder
```

`--verify_order` re-embeds the first rows of one file with Ankh-Large and prints a cosine score, to confirm that the row order of the `.npy` files matches the sorted file names. Two of eight shuffled-allele runs in the paper stayed at a constant output; `check_controls.py` lists them. `scripts/rebuild_from_iedb.py` is a separate helper that builds one allele's positive and negative 9-mer sets from a raw IEDB export (it prints the export's column headers and stops if it cannot identify the columns).

## Reproducibility notes

Training scripts do not set a global random seed, so repeated runs differ slightly (Attn gave AUC 0.9300 and 0.9381 in two runs; the paper reports the second). Data shuffles in `import_data.py` use `random_state=42`.

A re-run of pHLADeep-Concat on 14 December 2026, from a clean checkout of `main` (commit `0a76f6e`), with the Step 3 command (20 epochs) on all 11 alleles (63,745 training and 15,948 test pairs), gave AUC 0.9578, sensitivity 0.8879, specificity 0.8981 and MCC 0.7403, against 0.9585, 0.8848, 0.8971 and 0.7351 in the paper. It took about 7 minutes on one NVIDIA RTX 5070. This was a single run. The Attn and Pep variants, the baselines and the external validation were not re-run.

---

## Tests

`tests/test_data.py` checks the FASTA data without a GPU: per-allele counts against the manuscript (79,693 pairs in total), header and 9-mer format, no exact peptide shared between train and test, and no peptide labelled both positive and negative. Run `python -m pytest tests -q` from the repository root. A GitHub Actions workflow runs these tests and byte-compiles the scripts on every push and pull request. These checks do not retrain or evaluate any model, and the overlap test is exact-match only (it does not measure sequence similarity).

---

## Licence

The code in this repository is released under the MIT licence (see `LICENSE`). This does not cover third-party material:

- **Ankh-Large** (used to compute embeddings) is distributed by its authors under CC BY-NC-SA 4.0 according to its Hugging Face model card. Check its terms before sharing embeddings or model weights derived from it.
- **IEDB data**: the IEDB states that its data are public domain and asks for acknowledgement; please cite the IEDB (Vita et al., *Nucleic Acids Res.* 2025;53(D1):D436–D443).
- **NetMHCpan 4.2** and **MHCflurry 2.0** are separate tools with their own licences.

---

## Citation

If you use pHLADeep in your work, please cite:

> Yuune JPT, Le VT, Nguyen DQ, Nguyen DL, Ou YY. pHLADeep: Protein Language Model-Based HLA Class I Binding Prediction with External Validation on MS-Confirmed Cancer Neoepitopes. Manuscript in preparation; see `CITATION.cff`.

---

## Acknowledgements

This work was supported by the National Science and Technology Council, Taiwan, under Grant No. NSTC 112-2221-E-155-020-MY3, NSTC 114-2221-E-155-028-MY3, and NSTC 115-2811-E-155-003.
