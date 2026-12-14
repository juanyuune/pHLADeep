# Data dictionary

Per-allele FASTA files for the 11 HLA class I alleles used in pHLADeep. Counts below were computed from the files in this folder.

| Folder | Train positive | Train negative | Test positive | Test negative | Total |
|---|---|---|---|---|---|
| HLA-A0101 | 5,309 | 2,150 | 1,328 | 538 | 9,325 |
| HLA-A0201 | 5,498 | 3,577 | 1,375 | 895 | 11,345 |
| HLA-A0301 | 1,919 | 2,325 | 480 | 582 | 5,306 |
| HLA-A1101 | 5,957 | 1,740 | 1,490 | 436 | 9,623 |
| HLA-A2402 | 8,188 | 1,053 | 2,048 | 264 | 11,553 |
| HLA-B0702 | 11,437 | 1,979 | 2,860 | 495 | 16,771 |
| HLA-B0801 | 837 | 972 | 210 | 243 | 2,262 |
| HLA-B3501 | 7,731 | 578 | 1,933 | 145 | 10,387 |
| HLA-B4001 | 26 | 264 | 7 | 66 | 363 |
| HLA-B5101 | 48 | 480 | 12 | 120 | 660 |
| HLA-B5701 | 376 | 1,301 | 95 | 326 | 2,098 |
| **All** | 47,326 | 16,419 | 11,838 | 4,110 | 79,693 |

## Files and format
- Each allele folder holds `train_pos.fasta`, `train_neg.fasta`, `test_pos.fasta` and `test_neg.fasta`.
- Header format: `>HLA-A0101_PEPTIDE`; the next line is the 9-mer peptide sequence.
- Splits: 80:20 stratified random sampling per allele (training:test), applied independently for each allele.

## Source and processing
- Source: Immune Epitope Database (IEDB), linear 9-mer peptides, MHC binding assays, human host, queried per allele. The database was accessed in October 2026; the release number was not recorded.
- Positives are peptides with a positive outcome and negatives those with a negative outcome in the IEDB export.
- Not included: embeddings, trained weights, the HLA pseudo-sequence file and the external neoepitope set (Gurung et al., Nat. Biotechnol. 2024).
