"""Convert official UCI files into the CSV format read by run_agdpc.py
(features first, ground-truth label in the last column).

Download the original files from https://archive.ics.uci.edu into one folder
and run:  python scripts/prepare_uci.py --raw <folder> --out data/

Preprocessing follows Section 2.4.1 of the article: the WDBC identifier column
is removed; Vote is encoded y=1, n=0, ?=0.5 and all 435 records are kept;
SPECTF Heart uses SPECTF.train (80 records) only; Wine Quality-White uses the
4,898 white wines with the quality score as the class. Min-max normalisation
is applied inside AG-DPC, not here.

NOTE: written from the documented UCI file layouts. Check the row and column
counts printed by this script against data/datasets.csv.
Synthetic datasets, Ringnorm (7,400-instance version), Letter Recognition and
Statlog (Shuttle) are not converted here; place them in data/ as CSV directly.
"""
import argparse, csv, os


def write(out, name, rows):
    path = os.path.join(out, name)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"{name}: {len(rows)} rows, {len(rows[0]) - 1} features")


def lines(path, sep=","):
    with open(path) as f:
        return [l.strip().split(sep) if sep else l.split() for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", default="data")
    a = ap.parse_args(); r = lambda f: os.path.join(a.raw, f)
    if os.path.exists(r("wdbc.data")):        # id, diagnosis, 30 features
        write(a.out, "Breast_Cancer_WDBC.csv", [x[2:] + [x[1]] for x in lines(r("wdbc.data"))])
    if os.path.exists(r("house-votes-84.data")):  # party, 16 votes
        enc = {"y": "1", "n": "0", "?": "0.5"}
        write(a.out, "Vote.csv", [[enc[v] for v in x[1:]] + [x[0]] for x in lines(r("house-votes-84.data"))])
    if os.path.exists(r("SPECTF.train")):     # label first, 44 features
        write(a.out, "SPECTF_Heart.csv", [x[1:] + [x[0]] for x in lines(r("SPECTF.train"))])
    if os.path.exists(r("winequality-white.csv")):  # ';' separated, header, quality last
        write(a.out, "Wine_Quality_White.csv", lines(r("winequality-white.csv"), ";")[1:])
    if os.path.exists(r("movement_libras.data")):  # 90 features, class last
        write(a.out, "Libras_Movement.csv", lines(r("movement_libras.data")))
    if os.path.exists(r("mfeat-pix")):        # 2000 x 240, classes 0-9 in blocks of 200
        write(a.out, "Mfeat.csv", [x + [str(i // 200)] for i, x in enumerate(lines(r("mfeat-pix"), None))])


if __name__ == "__main__":
    main()
