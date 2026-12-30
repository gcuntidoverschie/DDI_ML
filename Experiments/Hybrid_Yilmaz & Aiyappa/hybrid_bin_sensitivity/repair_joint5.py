"""Recover the two affected CSVs from an existing five-bin run."""
import argparse
import csv
import itertools
from pathlib import Path
import numpy as np
import hybrid_controls as h


def repair(source, dest):
    with (source/"joint5_runs.csv").open() as f:
        runs = list(csv.DictReader(f))
    fields = h.JOINT_COLUMNS[:6]
    expected = {tuple(row[k] for k in fields): row for row in runs}
    if not runs or len(expected) != len(runs):
        raise ValueError("Missing or duplicate run identifiers")
    cells = {key:{} for key in expected}
    fixed = 0
    with (source/"joint5_bins.csv").open() as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != h.JOINT_COLUMNS:
            raise ValueError("Unexpected joint-bin header")
        for row in reader:
            # Only the five leading columns were shifted in later batches.
            if row[0] in (*h.PANELS, "cres_val"):
                row[:5] = row[1:5]+row[:1]
                fixed += 1
            key = tuple(row[:6])
            cell = tuple(map(int,row[6:8]))
            if len(row)!=len(h.JOINT_COLUMNS) or key not in cells or cell in cells[key]:
                raise ValueError(f"Invalid row or duplicate at line {reader.line_num}")
            cells[key][cell] = row

    # The independently saved run summaries provide a check on each repair.
    required = set(itertools.combinations_with_replacement(range(1,6),2))
    for key, group in cells.items():
        ref = expected[key]
        valid = [r for r in group.values() if r[11]]
        if set(group)!=required or len(valid)!=int(ref["eligible_bins"]):
            raise ValueError(f"Incomplete bin data for {key}")
        if valid:
            weights = [float(r[10]) for r in valid]
            auc = np.array([float(r[11]) for r in valid])
            gap = abs(auc-.5)
            np.testing.assert_allclose(
                [np.average(auc,weights=weights),np.average(gap,weights=weights),
                 auc.mean(),gap.mean()],
                [float(ref[k]) for k in ("within_auc","mean_abs_gap","macro_auc","macro_abs_gap")],
                atol=1e-10, rtol=0)
        else:
            for k in ("within_auc","mean_abs_gap","macro_auc","macro_abs_gap"):
                ref[k] = None
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"joint5_bins.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(h.JOINT_COLUMNS)
        for group in cells.values():
            writer.writerows(group.values())
    h.sensitivity(dest,runs)
    print(f"Verified {len(runs)} runs. Corrected {fixed} rows. Reports saved in {dest}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Existing results directory")
    parser.add_argument("dest",type=Path,help="New directory for the two repaired reports")
    args = parser.parse_args()
    repair(args.source,args.dest)
