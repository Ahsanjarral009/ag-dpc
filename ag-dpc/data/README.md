# Data

Datasets are not redistributed. Obtain the UCI datasets from https://archive.ics.uci.edu (licences and DOIs in Supplementary Table S1 for the three Stage II datasets) and the synthetic sets from the DPC-FM (Waqas et al., 2026) and SMMP (Guan et al., 2023) benchmarks.

Expected format: one CSV per dataset, named as in `datasets.csv`, with numeric features first and the ground-truth label in the last column (a header row is allowed). `../scripts/prepare_uci.py` converts the raw UCI files for WDBC, Vote, SPECTF Heart, Wine Quality-White, Libras Movement and Mfeat.

`datasets.csv` gives n, d and the supplied C for every dataset. C equals the number of ground-truth classes, except for zelnik4, whose ground truth has four clusters plus a noise class and for which C = 4 is supplied.

[AUTHOR ACTION: if licences allow, add the exact synthetic files used, or their download links, so that `run_agdpc.py` can be run end to end.]
