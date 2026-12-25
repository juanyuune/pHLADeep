#!/usr/bin/env python3
"""Read-only inspection of raw IEDB 'mhc_ligand_table_export_*.xlsx' files (written 2026-12-25).
Prints, for each workbook: the 'Query Parameters' sheet, the headers that mention MHC / allele / assay
details, and the most common values of the name/allele columns. Writes nothing.
usage: python3 inspect_iedb_exports.py <folder with the xlsx files>"""
import glob, os, sys, collections
from openpyxl import load_workbook

folder = sys.argv[1]
for f in sorted(glob.glob(os.path.join(folder, "mhc_ligand_table_export_*.xlsx"))):
    wb = load_workbook(f, read_only=True)
    print("=====", os.path.basename(f), "sheets:", wb.sheetnames)
    if "Query Parameters" in wb.sheetnames:
        for row in wb["Query Parameters"].iter_rows(values_only=True):
            r = [str(c)[:120] for c in row if c is not None]
            if r:
                print("  QP:", r)
    ws = wb[wb.sheetnames[0]]
    it = ws.iter_rows(values_only=True)
    hdr = [("" if c is None else str(c)) for c in next(it)]
    keys = ("mhc", "allele", "assay - method", "assay - technique", "assay - units", "assay - quant")
    cand = [(i, h) for i, h in enumerate(hdr) if any(k in h.lower() for k in keys)]
    print("  candidate columns:", cand)
    cnt = collections.defaultdict(collections.Counter)
    for k, row in enumerate(it):
        if k > 60000:
            break
        for i, h in cand:
            if "name" in h.lower() or "allele" in h.lower():
                cnt[h][str(row[i])[:30]] += 1
    for h, c in cnt.items():
        print("  values", h, c.most_common(14))
