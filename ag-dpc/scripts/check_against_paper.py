"""Compare outputs/agdpc_summary.csv with the AG-DPC column of the reported
tables (results/reported/T3-T6, S3-S6) at four decimals and with the
structural decisions of Supplementary Table S2."""
import csv, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "reported")
TABLES = {"NMI": ["T3_synthetic_NMI.csv", "T5_realworld_NMI.csv"],
          "ARI": ["T4_synthetic_ARI.csv", "T6_realworld_ARI.csv"],
          "Purity": ["S3_synthetic_Purity.csv", "S5_realworld_Purity.csv"],
          "RI": ["S4_synthetic_RI.csv", "S6_realworld_RI.csv"]}
norm = lambda s: s.replace("†", "").replace("§", "").strip()
rep = {}
for metric, files in TABLES.items():
    for f in files:
        for r in csv.DictReader(open(os.path.join(R, f), encoding="utf8")):
            rep[(norm(r["Dataset"]), metric)] = r["AG-DPC"]
dec = {norm(r["Dataset"]): r for r in csv.DictReader(open(os.path.join(R, "S2_datasets_and_decisions.csv"), encoding="utf8"))}
summ = os.path.join(ROOT, "outputs", "agdpc_summary.csv")
if not os.path.exists(summ):
    sys.exit("run scripts/run_agdpc.py first")
bad = 0; n = 0
for r in csv.DictReader(open(summ)):
    for metric in TABLES:
        exp = rep.get((r["dataset"], metric))
        if exp is None: continue
        n += 1
        got = f"{float(r[metric]):.4f}"
        if got != exp:
            bad += 1; print(f"MISMATCH {r['dataset']:20s} {metric:6s} got {got} reported {exp}")
    d = dec.get(r["dataset"])
    if d and (str(d["k"]) != r["k"] or str(d["n_roots"]) != r["n_roots"] or d["Branch"] != r["branch"]):
        bad += 1; print(f"MISMATCH {r['dataset']} decisions got k={r['k']} roots={r['n_roots']} {r['branch']}; S2: k={d['k']} roots={d['n_roots']} {d['Branch']}")
print(f"{n} metric cells compared, {bad} mismatches")
sys.exit(1 if bad else 0)
