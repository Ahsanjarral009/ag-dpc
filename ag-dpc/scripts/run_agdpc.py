"""Run the frozen AG-DPC implementation on every dataset present in data/.

Input format: one CSV per dataset (name given in data/datasets.csv), numeric
features in all columns except the LAST, which holds the ground-truth label.
A header row is allowed. Labels are used only for scoring, after clustering.

Outputs (outputs/):
  labels/<file>.txt      one predicted label per line, input row order
  agdpc_summary.csv      n, d, C, selected k, n_roots, branch, #clusters,
                         noise points, NMI, ARI, Purity, RI, seconds
  run_info.json          code MD5, Python/NumPy/SciPy versions, platform

AG-DPC is deterministic: no random seed is involved. Letter Recognition and
Statlog (Shuttle) need about 9.6 GB and 81 GB with the full distance matrix of
the frozen code; they are skipped unless --large is given.
"""
import argparse, csv, hashlib, json, os, platform, sys, time
import numpy as np
import scipy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import dpc_anb_m_unified as ag  # noqa: E402

FROZEN_MD5 = "d0f031f5454d210e7f8abd83e9d53e14"


def rand_index(y, p):
    _, yi = np.unique(y, return_inverse=True)
    _, pi = np.unique(p, return_inverse=True)
    M = np.zeros((pi.max() + 1, yi.max() + 1)); np.add.at(M, (pi, yi), 1)
    c2 = lambda x: x * (x - 1) / 2
    n = M.sum(); tot = c2(n)
    same_both = c2(M).sum()
    same_p = c2(M.sum(1)).sum(); same_y = c2(M.sum(0)).sum()
    return float((tot + 2 * same_both - same_p - same_y) / tot)


def structure(X, C):
    """Recompute the selected k and n_roots exactly as the entry point does."""
    Xn = ag.minmax(X); n = len(Xn)
    knn, kd = ag._knn(Xn)
    max_k = int(np.ceil(np.sqrt(n))) if n > 200 else max(15, int(round(n / 10)))
    k = min(ag._stable_k(knn, kd, max_k), n - 1)
    s = kd[:, 1:k].sum(1); s[s <= 0] = ag.EPS
    rho = k / s
    n_roots = int((~(rho[knn[:, 1:k]] > rho[:, None]).any(1)).sum())
    return k, n_roots


def load(path):
    rows = list(csv.reader(open(path, encoding="utf8")))
    try:
        [float(v) for v in rows[0][:-1]]
    except ValueError:
        rows = rows[1:]
    X = np.array([[float(v) for v in r[:-1]] for r in rows])
    y = np.array([r[-1] for r in rows])
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--large", action="store_true", help="also run n >= 20,000")
    a = ap.parse_args()
    code_md5 = hashlib.md5(open(os.path.join(ROOT, "dpc_anb_m_unified.py"), "rb").read()).hexdigest()
    if code_md5 != FROZEN_MD5:
        print(f"WARNING: dpc_anb_m_unified.py MD5 {code_md5} differs from the frozen {FROZEN_MD5}")
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    manifest = list(csv.DictReader(open(os.path.join(a.data, "datasets.csv"), encoding="utf8")))
    out = []
    for m in manifest:
        path = os.path.join(a.data, m["file"])
        if not os.path.exists(path):
            print(f"skip {m['name']}: {m['file']} not found"); continue
        if int(m["n"]) >= 20000 and not a.large:
            print(f"skip {m['name']}: n >= 20,000 (use --large)"); continue
        X, y = load(path); C = int(m["C"])
        t0 = time.time()
        z, geom = ag.dpc_anb_m_unified(X, C, return_geometry=True)
        sec = time.time() - t0
        k, n_roots = structure(X, C)
        mt = ag.metrics(y, z)
        np.savetxt(os.path.join(a.out, "labels", m["file"].replace(".csv", ".txt")), z, fmt="%d")
        row = dict(dataset=m["name"], n=len(X), d=X.shape[1], C=C, k=k, n_roots=n_roots,
                   branch=geom, clusters=int(len(set(z) - {C + 1})),
                   noise_points=int((z == C + 1).sum()) if geom == "spatial" else 0,
                   NMI=round(float(mt["NMI"]), 4), ARI=round(float(mt["ARI"]), 4),
                   Purity=round(float(mt["Purity"]), 4), RI=round(rand_index(y, z), 4),
                   seconds=round(sec, 2))
        out.append(row); print(row)
    if out:
        with open(os.path.join(a.out, "agdpc_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    json.dump(dict(code_md5=code_md5, frozen_md5=FROZEN_MD5, python=sys.version.split()[0],
                   numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                   random_seed=None, note="AG-DPC is deterministic; no seed is used."),
              open(os.path.join(a.out, "run_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
