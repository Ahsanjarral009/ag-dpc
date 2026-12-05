# Runtime environment

## AG-DPC (Stage I)

- Dependencies: Python 3, NumPy, SciPy (`scipy.spatial.distance.cdist`, `scipy.cluster.hierarchy.linkage/fcluster`). No other packages, no GPU.
- Smoke-tested (imports and runs; not a reproduction of the reported results): Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Linux x86-64.
- Environment of the reported runs: **[AUTHOR ACTION: Python/NumPy/SciPy versions and OS of the original and revision runs; add the lock file as `environment/lock-stage1.txt`]**.
- Memory: the frozen code keeps the full sorted distance matrix, with a measured peak of 24·n² bytes (Table S10). A complete run took about 10 s and 3.4 GB at n = 12,000 on a shared two-core machine with 7 GB of memory (Table S26).

## Baselines (controlled comparison)

- WANN-DPC: official code (Xie et al., 2026). **[AUTHOR ACTION: commit hash or release used]**
- EGBDPM: official code (Zhang et al., 2026), run with NumPy 2.1.2, SciPy 1.14.1 and scikit-learn 1.5.2, the only versions that reproduced its paper (Supplementary Section S4). **[AUTHOR ACTION: commit hash]**

## Stage II (RAG interpretation)

Model revisions are fixed (see `REPRODUCIBILITY.md`, Section 5). Software versions: **[AUTHOR ACTION: torch, transformers, sentence-transformers, and any JSON-parsing or NLI packages, with versions; add as `environment/lock-stage2.txt`]**. Generation ran on CPU in bfloat16.
