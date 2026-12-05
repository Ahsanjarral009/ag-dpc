# AG-DPC: Adaptive-Geometry Density Peak Clustering

Code and reproducibility material for:

> Waqas, S. M., Ahsan, M., Rehman, F. U., Su'ud, M. M., Shaikh, Z., and Alam, M. M.
> *Adaptive-Geometry Density Peak Clustering with Retrieval-Augmented Generation for Cluster Interpretation: A Two-Stage Framework.* Frontiers in Computer Science (under revision).

AG-DPC is a density-peak method that decides from the data whether to partition spatially (over-segmentation and merging, when the density-dependency forest has more than one root) or by density rank (when it has at most one). Within the spatial branch, a collapse guard, a connectivity gate with a centroid-Ward fallback and an Otsu noise rule act only when their failure condition is detected. The number of clusters `C` is the only dataset-specific input.

## Contents

| Path | What it is |
|---|---|
| `dpc_anb_m_unified.py` | **Frozen AG-DPC implementation** used for every reported result (MD5 `d0f031f5454d210e7f8abd83e9d53e14`, as in Supplementary Table S8). NumPy + SciPy only. |
| `scripts/run_agdpc.py` | Runs AG-DPC on every dataset in `data/`, writes labels, structural decisions (k, n_roots, branch) and NMI/ARI/Purity/RI. |
| `scripts/check_against_paper.py` | Compares your run with the AG-DPC values of Tables 3–6 and S3–S6 and the decisions of Table S2. |
| `scripts/prepare_uci.py` | Converts the official UCI files to the expected CSV format. |
| `data/datasets.csv` | Dataset manifest: n, d, the supplied C, sources and preprocessing notes. |
| `results/reported/` | Every result table of the article and supplement as CSV (see its README). |
| `environment/` | Runtime environment: requirements and the documented software and model versions. |
| `REPRODUCIBILITY.md` | Determinism, random seeds, constants, Stage II configuration, and what each file reproduces. |
| `CHECKSUMS.md5` | MD5 of every file in this release. |

> The previous version of `dpc_anb_m_unified.py` in this repository (MD5 `941df33c…`) was an earlier development version **without the connectivity gate**. It does not reproduce the reported Vote and Libras Movement results. Use the frozen file above.

## Quick start

```bash
pip install -r environment/requirements.txt
```

```python
from dpc_anb_m_unified import dpc_anb_m_unified, metrics
labels, branch = dpc_anb_m_unified(X, C, return_geometry=True)   # branch: 'spatial' or 'density-rank'
print(metrics(y_true, labels))                                   # NMI, ARI, Purity
```

Noise points, when the noise rule fires, receive label `C + 1`.

## Reproducing Stage I

1. Put each dataset in `data/` as CSV (features first, label last; file names as in `data/datasets.csv`). For UCI datasets, run `python scripts/prepare_uci.py --raw <folder-with-UCI-files> --out data/`.
2. Run `python scripts/run_agdpc.py`. Letter Recognition and Statlog (Shuttle) are skipped unless `--large` is given, because the frozen code stores the full distance matrix (about 9.6 GB and 81 GB).
3. Run `python scripts/check_against_paper.py`.

AG-DPC is deterministic, so a correct setup reproduces the reported values exactly on the 20 re-executable datasets.

## License

`[AUTHOR ACTION: choose and add a LICENSE file]`
