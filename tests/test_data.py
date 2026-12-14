"""Smoke tests on the FASTA data in data/. No GPU, embeddings or model weights needed.

Run from the repository root:  python -m pytest tests -q   (or: python tests/test_data.py)
"""
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SPLITS = ("train_pos", "train_neg", "test_pos", "test_neg")
AA = set("ACDEFGHIKLMNPQRSTVWY")

# Counts reported in the manuscript (Table 1) and data/README_data.md.
EXPECTED = {
    "HLA-A0101": (5309, 2150, 1328, 538),
    "HLA-A0201": (5498, 3577, 1375, 895),
    "HLA-A0301": (1919, 2325, 480, 582),
    "HLA-A1101": (5957, 1740, 1490, 436),
    "HLA-A2402": (8188, 1053, 2048, 264),
    "HLA-B0702": (11437, 1979, 2860, 495),
    "HLA-B0801": (837, 972, 210, 243),
    "HLA-B3501": (7731, 578, 1933, 145),
    "HLA-B4001": (26, 264, 7, 66),
    "HLA-B5101": (48, 480, 12, 120),
    "HLA-B5701": (376, 1301, 95, 326),
}


def read_fasta(path):
    headers, seqs = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            headers.append(line[1:])
        elif line:
            seqs.append(line)
    return headers, seqs


def load(allele):
    return {s: read_fasta(DATA / allele / f"{s}.fasta") for s in SPLITS}


def test_alleles_present():
    assert sorted(p.name for p in DATA.glob("HLA-*")) == sorted(EXPECTED)


def test_counts_match_manuscript():
    total = 0
    for allele, expected in EXPECTED.items():
        d = load(allele)
        counts = tuple(len(d[s][1]) for s in SPLITS)
        assert counts == expected, (allele, counts, expected)
        total += sum(counts)
    assert total == 79693


def test_format():
    for allele in EXPECTED:
        for split, (headers, seqs) in load(allele).items():
            assert len(headers) == len(seqs), (allele, split)
            for h, s in zip(headers, seqs):
                assert h == f"{allele}_{s}", (allele, split, h)
                assert len(s) == 9 and set(s) <= AA, (allele, split, s)


def test_no_train_test_overlap():
    for allele in EXPECTED:
        d = load(allele)
        train = set(d["train_pos"][1]) | set(d["train_neg"][1])
        test = set(d["test_pos"][1]) | set(d["test_neg"][1])
        assert not train & test, (allele, len(train & test))


def test_no_label_conflict():
    for allele in EXPECTED:
        d = load(allele)
        pos = set(d["train_pos"][1]) | set(d["test_pos"][1])
        neg = set(d["train_neg"][1]) | set(d["test_neg"][1])
        assert not pos & neg, (allele, len(pos & neg))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
