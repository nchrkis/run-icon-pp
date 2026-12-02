# Synthetic data of the paper

All synthetic data are recreated exactly from their seeds by one script, `make_synthetic.py`; nothing has to be
downloaded. Requirements: numpy, scipy and, for the 47 and 94 GB files, pandas and scikit-learn (versions in
`requirements.txt`; the 47 and 94 GB files are exact only with that scikit-learn version).

```
python make_synthetic.py                                          # the 22 generated data sets of 10^6 data points
python make_synthetic.py --big                                    # also the three files larger than memory
python make_synthetic.py --only mixture_K5_delta6_r1_d10_rep0     # one data set
python make_synthetic.py --list                                   # the names of all data sets
```

The files are written into the folder `generated/` (change it with `--out`).

## The 22 generated data sets of 10^6 data points

Each has 10^6 data points in d = 10 dimensions (about 70 MB per file), written with 6 significant digits.

| Data sets | Construction |
|---|---|
| `mixture_K{3,5,10}_delta{6,4,2.5}_r{1,10}_d10_rep0` (18) | K isotropic Gaussian components of unit variance; the closest centres are delta standard deviations apart; weights equal (r1) or decreasing so that the largest is ten times the smallest (r10) |
| `mixture_K5_delta6_r1_d10_rep0`, `mixture_K5_delta4_r1_d10_rep0` | the two mixtures of the verification suite (among the 18) |
| `nested_K3_delta12_r1_d10_in5_rep0`, `nested_K5_delta12_r1_d10_in5_rep0` | K = 3 or 5 groups 12 standard deviations apart, each made of two components 5 standard deviations apart |
| `gauss_d10_rep0` | one Gaussian with standard deviations from 1 to 3 (no clusters) |
| `uniform_d10_rep0` | uniform on the unit hypercube (no clusters) |

The seed of each data set is derived from its name (`seed_of` in `make_synthetic.py`).

## The three files larger than memory

They are written only with `--big` (175 GB in all) or one at a time with `--only`, and each needs the corresponding free
disk space.

| File | Size | Construction |
|---|---|---|
| `synthetic_big_mixture_K6` | 34 GB | 5x10^8 data points in d = 10 dimensions: a mixture as above with six components of equal weight, the closest centres delta = 4 standard deviations apart (the clusters overlap), seed 6. Written in blocks of 250,000 data points; block i draws its labels and noise from a generator seeded with (6, i), so the blocks are made in parallel and the file does not depend on the number of processes. 4 significant digits. Also writes `synthetic_big_mixture_K6_info.json` with the centres, the weights and the number of data points of each component. About 5 minutes on the machine of the paper. |
| `synthetic_big_data` | 47 GB | 5x10^6 data points in d = 500 dimensions: five isotropic clusters of equal size made with scikit-learn's `make_blobs` (standard deviation 1.5); the centres are uniform in (-10, 10)^500, drawn with seed 42 and written to `true_centers.txt`. Blocks of 100,000 data points; the block that starts at data point i uses the seed 42 + i. |
| `synthetic_big_data_1e7` | 94 GB | 10^7 data points of the same construction; since the blocks do not depend on the total, its first 5x10^6 data points are the 47 GB file. About 40 minutes on the machine of the paper. |

For example:

```
python make_synthetic.py --only synthetic_big_mixture_K6       # 34 GB
python make_synthetic.py --only synthetic_big_data             # 47 GB
python make_synthetic.py --only synthetic_big_data_1e7         # 94 GB
```
