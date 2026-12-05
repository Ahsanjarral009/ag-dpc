# Reproducibility information

This file answers the reviewers' requests on runtime environment, random seeds, scripts, outputs and reproducibility (Reviewer 1, Comment 3). Every value here comes from the article, its Supplementary Material or the frozen code. Items marked **[AUTHOR ACTION]** are details that the article does not record and that only the authors' run records can supply. They must be filled in before this repository is cited as complete.

## 1. Determinism

- **AG-DPC (Stage I) is deterministic and uses no random numbers.** Distances are computed in full, and each row is sorted with a stable sort, so tied distances keep index order. Every later step (scale selection, root count, branch, collapse guard, border links, gate, Ward on centroids, Otsu) is a deterministic function of the data and `C`. One run per dataset is therefore complete.
- **WANN-DPC** is deterministic. **EGBDPM** fixes its own random seed inside the authors' code. Each setting was run once (Section 2.4.3).
- **Stage II** uses greedy decoding with seed 0, so generation is deterministic for a fixed model revision, numeric precision (bfloat16) and hardware (CPU).

## 2. Random seeds

| Analysis | Seed / randomness | Source |
|---|---|---|
| AG-DPC clustering, ablation, branch arms, sensitivity | none (deterministic) | Section 2.2.13; Tables 8, S22, S23 |
| Stability analysis (90% subsamples, row orders, 1% feature noise) | seed 2026 | Table S24 |
| Controlled synthetic study, 10 samples per setting | **[AUTHOR ACTION: list the 10 seeds]** | Table S25 |
| WANN-DPC | none (deterministic) | Section 2.4.3 |
| EGBDPM | seed fixed in the authors' released code | Section 2.4.3 |
| Stage II generation (Qwen2.5-1.5B-Instruct) | seed 0, greedy decoding | Table 2 |
| Shuffling of claim units for blinded evaluation | fixed seed **[AUTHOR ACTION: value]** | Section 2.4.6 |
| Bootstrap intervals, Stage II (10,000 resamples) | **[AUTHOR ACTION: seed]** | Section 2.4.6, Table S7 |
| Bootstrap intervals of median differences, Stage I | **[AUTHOR ACTION: seed and number of resamples]** | Table S15 |

## 3. Runtime environment

See `environment/ENVIRONMENT.md`. In summary:

- **AG-DPC needs only Python 3, NumPy and SciPy.** The frozen file was smoke-tested (it imports and runs; this is not a reproduction of the paper) with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1.
- **Versions used for the reported runs:** **[AUTHOR ACTION: add the environment lock file of the original and revision runs]**.
- **EGBDPM baseline:** reproduces its paper only with NumPy 2.1.2, SciPy 1.14.1 and scikit-learn 1.5.2 (Supplementary Section S4).
- **Hardware:** the revision runtime and memory measurements (Table S26) used a shared two-core cloud machine with 7 GB of memory.

## 4. Constants of the frozen implementation

All constants are fixed for every dataset and metric (Supplementary Table S8, also `results/reported/S8_specification.csv`):

| Step | Rule / constant | Location in `dpc_anb_m_unified.py` |
|---|---|---|
| Candidate range | k_max = ceil(sqrt(n)) for n > 200, else max(15, round(n/10)) | `dpc_anb_m_unified` |
| Candidates | k = 2, 2+Δk, …, Δk = max(1, ceil(k_max/20)) | `_stable_k` (`n_samples=20`) |
| Stable k | mode of root count (ties to smaller count); rounded mean of its candidates | `_stable_k` |
| Density | ρ_i = k / Σ_{j=1}^{k-1} d_ij | `_subclusters`, entry point |
| Branch | density rank if n_roots ≤ 1 | entry point |
| Collapse guard | k ← max(3, floor(0.7k)) while sub-clusters < max(C, 2) and k > 3 | `_spatial` |
| Border neighbours | k_b = max(2, min(round(k/2), 2·floor(ln n))) | `_spatial` |
| Bridge fraction | η = 0.1 | `_spatial(eta=0.1)` |
| Connectivity gate | centroid-Ward if border-link components > C | `_spatial` |
| Noise rule | Otsu on 64-bin histogram of θ; label C+1 only if 5% < fraction < 30% | `_otsu`, `_spatial` |

## 5. Stage II configuration (from Table 2 of the article)

| Component | Setting |
|---|---|
| Embedding | sentence-transformers/all-MiniLM-L6-v2, revision 1110a24, 384-d, exact cosine, per-dataset corpus |
| Retrieval | k_r = 4 passages, highest score first; chunks of 180 words, 30-word overlap |
| Generator | Qwen/Qwen2.5-1.5B-Instruct, revision 989aa79, bfloat16, CPU, greedy, max 448 new tokens, seed 0 |
| Output | JSON claims with evidence IDs, forced prefix `{"claims": [`, programmatic ID validation, deterministic abstention (condition B) |
| Evaluator A | MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, revision 6f5cf0a |
| Evaluator B | facebook/bart-large-mnli, revision d7645e1 |
| Adjudicator | FacebookAI/roberta-large-mnli, revision 2a8f12d |
| Thresholds | entailment ≥ 0.5 supported, ≥ 0.2 partial; diagnostic ≥ 0.5 |
| Cases | 30 evaluation cases (10 per dataset), 6 abstention probes, two conditions each |

The corpus is not redistributed, because it contains short excerpts from copyrighted sources; Supplementary Table S1 lists its sources so it can be reassembled.

## 6. What each item reproduces

| Article result | Reproduced by | Status in this repository |
|---|---|---|
| AG-DPC NMI/ARI/Purity/RI, 20 datasets (Tables 3–6, S3–S6) | `scripts/run_agdpc.py` + `check_against_paper.py` | **included** (datasets must be placed in `data/`) |
| Structural decisions (Table S2, S9) | `scripts/run_agdpc.py` (k, n_roots, branch, noise) | **included** |
| Reported values of every table | `results/reported/*.csv` | **included** |
| Predicted label vectors of the submitted runs | — | **[AUTHOR ACTION: add `outputs/labels/` from the frozen run record]** |
| Ablation, branch arms, sensitivity, stability, synthetic study (Tables 8, S22–S25) | parameterised copy of the frozen code and revision scripts | **[AUTHOR ACTION: add]** |
| Run time and memory (Tables S10, S26) | revision measurement scripts | **[AUTHOR ACTION: add]** |
| Row-blocked neighbour step and Letter/Shuttle re-runs (Section S2) | revision script | **[AUTHOR ACTION: add]** |
| WANN-DPC and EGBDPM controlled runs (Table 7, S12–S14) | baseline wrapper scripts, grids, raw outputs | **[AUTHOR ACTION: add]** |
| Statistical tests (Tables S15, S16) | statistics scripts | **[AUTHOR ACTION: add]** |
| Stage II pipeline, prompts, raw generations, evaluator labels (Tables 9, S7, S16–S20) | Stage II code and stored outputs | **[AUTHOR ACTION: add]** |
| Human-evaluation protocol materials (Section S5) | annotation guide and scoring script | **[AUTHOR ACTION: add]** |
| Revision analysis plan (Section S3, plan file MD5 e6270f78…) | plan file | **[AUTHOR ACTION: add]** |

## 7. Known reproducibility limits

- **Letter Recognition and Statlog (Shuttle):** the submitted rows have no recoverable run record. A re-run with a row-blocked neighbour step gives different values (NMI 0.4537 and 0.5393), and the submitted Letter row is internally inconsistent (Supplementary Section S2). Both are excluded from all counts and tests.
- **DPC-FM, DPC-KNN, IDPC, FKNN and DPC-DBFN** values are taken from published tables or were provided by the DPC-FM authors; they were not re-run here (Table S11).
- **SPECTF Heart:** the published baseline values use a 267-instance version; AG-DPC uses the 80-instance `SPECTF.train`.
