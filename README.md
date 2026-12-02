# RUN-ICON++

RUN-ICON++ computes RUN-ICON's selection of the number of clusters K (Christakis and Drikakis, *Mathematics* 2023,
11, 3063) for CSV files of any size, with RUN-ICON's criterion and decision rule. For each candidate K it runs k-means++
100 times per pass, ten passes, and selects the K with the highest mean recurrence of the dominant solution among the
candidates whose per-pass recurrence varies by at most 30% (U <= 30%); ties go to the smaller K.

Three techniques make it usable on large data:

1. **One reading of the file** (`runicon_sampler.py`): keeps all data points when they fit on the GPU, otherwise a uniform
   random sample of the largest size the GPU holds (bottom-k sampling), and records the minimum and maximum of every
   column over the whole file, so that the sample is scaled as the whole file would be.
2. **A GPU engine** (`runicon_engine.py`): computes the 100 runs of a pass at once with PyTorch, in 64-bit arithmetic,
   with the same random numbers as SciPy's k-means++. Without a GPU, the same engine runs on the CPU with SciPy.
3. **Early stopping** (on by default): the passes of a candidate end once its recurrence is clearly near 0% or 100%;
   eligible candidates close to the selected one are completed to all ten passes before the decision.

The main script is `runicon_plus.py`.

## Requirements

Python 3 with numpy, scipy and pandas; PyTorch with CUDA for the GPU engine (optional); scikit-learn only to generate
the 47 and 94 GB synthetic files. `requirements.txt` lists the versions used in the paper, with Python 3.14.6 and
CUDA 12.8 on two NVIDIA GeForce RTX 4060 GPUs.

```
pip install -r requirements.txt
```

## Usage

```
python runicon_plus.py data.csv [options]
```

The input is a CSV file with a header row. Columns that hold no numbers are left out; leave out other columns (an ID or
a class label) with `--drop-cols`.

**Example.** The included example data set (1,600 data points, three dimensions, four clusters):

```
python runicon_plus.py data/sample_clusters.csv
```

prints, among other lines,

```
candidates: K=3 55.9% (U 18%), K=4 96.6% (U 8%), K=5 28.6% (U 21%), ...
K = 4 | recurrence 96.6%, U 8.0% | next eligible K = 3 at 55.9% (margin 40.7 points) | 1,600 rows x 3 columns, all rows
```

More examples:

```
python runicon_plus.py wine.csv --kmax 12                     # candidates K = 3 to 12
python runicon_plus.py HIGGS.csv --drop-cols label            # leave out the label column
python runicon_plus.py data.csv --stop 0                      # always ten passes (no early stopping)
python runicon_plus.py data.csv --max-rows 100000             # a sample of 100,000 data points
python runicon_plus.py data.csv --device cpu                  # CPU engine, several candidates in parallel
python runicon_plus.py big_file.csv --kmax 20 --chunk 100000  # a file larger than memory
```

### Options

| Option | Meaning (default) |
|---|---|
| `--kmin`, `--kmax` | smallest and largest candidate K (3 and 10) |
| `--max-rows` | largest sample size: a number, or `auto` = M_mem, the largest sample the GPU holds (auto) |
| `--seed` | seed of the sample (123) |
| `--kmeans-seed` | seed of the k-means++ runs (123) |
| `--tol` | tolerance for matching two runs: `auto` = 0.1 for at most 1,000 data points, otherwise 0.01 (auto) |
| `--stop` | early stopping, half-width h* in percentage points; 0 = always ten passes (3) |
| `--drop-cols` | comma-separated columns to leave out |
| `--chunk` | data points read at a time (200,000) |
| `--device` | `auto` (GPU if found), `cpu` or `cuda` (auto) |
| `--gpus` | GPUs to use, e.g. `0` or `0,1` (all) |
| `--lanes` | CPU engine: candidates computed in parallel (number of cores) |
| `--workdir` | folder for the sample and the results (`runicon_work`) |

With `--max-rows auto`, the sample size depends on the free GPU memory. It is printed and saved with the results; for a
repeatable result on another machine, set `--max-rows` to the saved value.

### Output

In `--workdir`: `results_<name>.csv` (for every candidate: the per-pass counts of the dominant group, the recurrence,
U and the number of passes), `summary_<name>.json` (the decision and the settings), `centres_<name>/K<k>.csv` (the
centres of the dominant solutions) and the sample (`pool_<name>.npz`, reused when the same file is run again). An
interrupted run resumes from the candidates already computed.

## Reproducing the results of the paper

Obtain the data as described in `DATASETS.md` (real data) and `synthetic/README.md` (synthetic data). All runs use the
default seeds (123), the default tolerance and, unless stated otherwise, candidates K = 3 to 10.

| Results | Command |
|---|---|
| D1-D8, all data points, ten passes / early stopping | `python runicon_plus.py <file>.csv --stop 0` / `python runicon_plus.py <file>.csv` |
| D1-D5, k-means++ seeds 1 to 20 | add `--kmeans-seed <s>` |
| D1-D8, tolerances 0.1 and 0.01 | add `--tol 0.1` or `--tol 0.01` |
| the two mixtures of the verification suite | `python runicon_plus.py generated/mixture_K5_delta6_r1_d10_rep0.csv --stop 0` (and `delta4`) |
| the 29 data sets of 10^6 data points, all data points | BNG: `--kmax 12 --stop 0`; generated: `--kmax 15 --stop 0`; BNG(JapaneseVowels) also `--drop-cols utterance,frame` |
| the same, k-means++ seeds 1 and 2 | add `--kmeans-seed 1` or `--kmeans-seed 2` |
| the samples | add `--max-rows <M>` with M = 10000, 30000, 100000, 200000, 400000; further sample seeds: `--seed 1` to `--seed 4` |
| HIGGS | `python runicon_plus.py HIGGS.csv --drop-cols label --stop 0`; samples with `--max-rows` (also 1000000 and 3000000) |
| the 34 GB file | `python runicon_plus.py synthetic_big_mixture_K6.csv --kmax 15 --max-rows 18000000` (seed 123; 18,000,000 was M_mem on the GPUs of the paper) |
| the 47 GB file | `python runicon_plus.py synthetic_big_data.csv --kmax 20 --chunk 100000` (seed 123); then with `--max-rows 720000 --seed 1` and `--seed 2` |
| the 94 GB file | `python runicon_plus.py synthetic_big_data_1e7.csv --kmax 20 --chunk 100000` (seed 123); then with `--max-rows 770000 --seed 1` and `--seed 2` |

Give every run its own `--workdir`.

**Early stopping.** In the paper, its effect on the 29 data sets and the samples was obtained without new runs, by
replaying the logged passes of the runs with `--stop 0` (with early stopping, the first passes of a candidate are the
first passes of its ten). `replay_early_stopping.py` does this for one group of data sets, for example the seven BNG
data sets, at the values of `--stop` of the paper's early-stopping table:

```
python replay_early_stopping.py work_bng_wine work_bng_satimage ... --stop 1 2 3 5
```

**Reference implementation.** Configuration (a) of the paper is the published code of Christakis and Drikakis; it is
not included here.
