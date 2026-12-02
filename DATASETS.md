# Data sets of the paper

The real data sets are not included; they are published by their owners under their own terms. Download them from
the addresses below and convert them with the scripts in `data_preparation/` (run the scripts in the folder of the
downloaded file; they write their output into the current folder). Every converted file is a CSV with a header row and
numeric columns only; the class labels go to a separate `<name>_labels.csv`, which RUN-ICON++ does not use.

The synthetic data are recreated from their seeds (last section). The example data set of the package is included as
`data/sample_clusters.csv` (1,600 data points in three dimensions from four generated clusters of 400).

## Verification suite and further data (D1-D8, HIGGS)

| Paper | File | Source (download) | Preparation |
|---|---|---|---|
| D1 2d-3c-no123 | `2d-3c-no123.csv` | Clustering benchmarks, https://github.com/deric/clustering-benchmark/tree/master/src/main/resources/datasets/artificial, file `2d-3c-no123.arff` | `python arff_to_csv.py 2d-3c-no123.arff class` |
| D2 2d-4c-no4 | `2d-4c-no4.csv` | same repository, `2d-4c-no4.arff` | `python arff_to_csv.py 2d-4c-no4.arff class` |
| D3 zelnik2 | `zelnik2.csv` | same repository, `zelnik2.arff` | `python arff_to_csv.py zelnik2.arff CLASS` |
| D4 square2 | `square2.csv` | same repository, `square2.arff` | `python arff_to_csv.py square2.arff class` |
| D5 Seeds | `seeds.csv` | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/236/seeds, file `seeds_dataset.txt` | `python seeds_to_csv.py seeds_dataset.txt` |
| D6 Wine | `wine.csv` | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/109/wine, file `wine.data` | `python wine_to_csv.py wine.data` |
| D7 Particles | `particles.csv` | Particles data of the SUN study, https://github.com/nchrkis/SUN_datasets (CC BY 4.0), file `Particles_lateral_0p12s.csv`, https://raw.githubusercontent.com/nchrkis/SUN_datasets/main/Particles_lateral_0p12s.csv | rename to `particles.csv`; two columns `x,y`, 146,400 data points, no label; used as provided |
| D8 USPS | `usps_raw.csv` | LIBSVM data sets, https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps, files `usps.bz2` and `usps.t.bz2` | `python libsvm_to_csv.py usps_raw 256 usps.bz2 usps.t.bz2` |
| HIGGS | `HIGGS.csv` | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/280/higgs, file https://archive.ics.uci.edu/static/public/280/higgs.zip (contains `HIGGS.csv.gz`) | `python higgs_to_csv.py HIGGS.csv.gz`; run RUN-ICON++ with `--drop-cols label` |

## The seven BNG data sets of 10^6 data points

Produced by OpenML's Bayesian Network Generator (https://www.openml.org). Each ARFF file is downloaded from
`https://openml.org/data/v1/download/<file>/<name>.arff`; the names contain parentheses, so quote them in a shell.

| Paper | File | Download | Preparation |
|---|---|---|---|
| BNG(wine) | `bng_wine.csv` | https://openml.org/data/v1/download/150675/BNG(wine).arff (OpenML data set 1185) | `python arff_fast_to_csv.py "BNG(wine).arff" class bng_wine` |
| BNG(satimage) | `bng_satimage.csv` | https://openml.org/data/v1/download/150673/BNG(satimage).arff | `python arff_fast_to_csv.py "BNG(satimage).arff" class bng_satimage` |
| BNG(pendigits) | `bng_pendigits.csv` | https://openml.org/data/v1/download/6352/BNG(pendigits).arff | `python arff_fast_to_csv.py "BNG(pendigits).arff" class bng_pendigits` |
| BNG(vehicle) | `bng_vehicle.csv` | https://openml.org/data/v1/download/6359/BNG(vehicle).arff | `python arff_fast_to_csv.py "BNG(vehicle).arff" Class bng_vehicle` |
| BNG(waveform-5000) | `bng_waveform.csv` | https://openml.org/data/v1/download/6362/BNG(waveform-5000).arff | `python arff_fast_to_csv.py "BNG(waveform-5000).arff" class bng_waveform` |
| BNG(JapaneseVowels) | `bng_japanesevowels.csv` | https://openml.org/data/v1/download/150792/BNG(JapaneseVowels).arff | `python arff_fast_to_csv.py "BNG(JapaneseVowels).arff" speaker bng_japanesevowels`; run RUN-ICON++ with `--drop-cols utterance,frame` |
| BNG(mfeat-zernike) | `bng_mfeat_zernike.csv` | https://openml.org/data/v1/download/5629/BNG(mfeat-zernike).arff | `python arff_fast_to_csv.py "BNG(mfeat-zernike).arff" class bng_mfeat_zernike` |

## Synthetic data

| Paper | Files | How to obtain |
|---|---|---|
| the 22 generated data sets of 10^6 data points, among them the two mixtures | `generated/*.csv` | `python synthetic/make_synthetic.py` |
| 34 GB file | `generated/synthetic_big_mixture_K6.csv` | `python synthetic/make_synthetic.py --only synthetic_big_mixture_K6` |
| 47 GB file | `generated/synthetic_big_data.csv` | `python synthetic/make_synthetic.py --only synthetic_big_data` |
| 94 GB file | `generated/synthetic_big_data_1e7.csv` | `python synthetic/make_synthetic.py --only synthetic_big_data_1e7` |

How each data set is constructed is described in `synthetic/README.md`.
