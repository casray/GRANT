# GRANT

Code for *GRANT: Granular ball allocation of node-level trust for noisy-label node classification* (submitted to Information Sciences).

GRANT splits a frozen, label-free node representation into granular balls (GBG). Inside each ball, the training nodes vote on each other's labels. The votes give every training node a soft target that sets how much of its label to correct and toward which class (NTA). A linear classifier with a noise transition matrix is then trained on these targets.

The code starts from the frozen GraphECL representations `H` that we release, not from raw node attributes. It covers ball generation, target construction, classifier training and hyperparameter selection. The encoder weights are not included.

## Files

```
grant/data.py        splits, label noise, loading H
grant/balls.py       GBG (Sec. 3.3, Algorithm 1)
grant/targets.py     NTA: votes, consensus, soft targets, direction gate (Sec. 3.4)
grant/classifier.py  linear classifier with T (Sec. 3.5)
grant/pipeline.py    full run with the hyperparameter selection of Sec. S1
run_grant.py         command line entry
configs/weight_decay.json
```

## Setup

Python >= 3.11.

```
pip install -r requirements.txt
```

We used Python 3.12, PyTorch 2.9.1, NumPy 2.4.4 and scikit-learn 1.8.0. Keep scikit-learn at 1.8.0, since the balls come from its k-means.

## Data

Download `<dataset>_seed<seed>.pt` from the [v1.0 release](https://github.com/casray/GRANT/releases/tag/v1.0) into `data/` (18 files, about 1.1 GB). Each file holds the GraphECL representation `H` for one dataset and seed, the labels `y` and the number of classes. GraphECL was pretrained once per dataset and seed and then frozen. The split (20/10/70), the noisy training labels and the initial classifier weights are generated from the seed in `grant/data.py`. Test labels are only used for the final score.

Datasets: `cora`, `citeseer`, `corafull`, `coauthorcs`, `amazonphoto`, `amazoncomputers`.
Noise: `pair0.3`, `pair0.4`, `pair0.45`, `uniform0.6`.

## Run

Quick check with one file (11 MB):

```
mkdir data
curl -L -o data/cora_seed0.pt https://github.com/casray/GRANT/releases/download/v1.0/cora_seed0.pt
python run_grant.py --dataset cora --seed 0 --noise pair0.4
```

This should give 75.78 accuracy and 71.05 Macro-F1, as in the paper.

Main table (6 datasets x 3 seeds x 3 pair noise rates):

```
python run_grant.py --dataset all --seed all --noise pair0.3 pair0.4 pair0.45
```

Results and the selected hyperparameters go to `outputs/results.json`. The balls are cached in `outputs/` after the first run of each dataset and seed. Use `--device cpu` or `--device cuda`.

## Results

Test accuracy (%), mean over seeds 0-2:

| | Cora | CiteSeer | CoraFull | Coauthor-CS | Amazon-Photo | Amazon-Computers | Avg. |
|---|---|---|---|---|---|---|---|
| Pair noise, mean of 30/40/45% (Table 3) | 78.21 | 69.31 | 56.61 | 90.98 | 92.92 | 84.21 | 78.71 |
| Uniform noise 60% (Table S9) | 79.24 | 67.15 | 59.36 | 90.63 | 92.92 | 86.52 | 79.31 |

We re-ran this code for the 54 pair-noise runs on the GPU used in the paper (AMD, ROCm) and got the same numbers. On the CPU, the Cora run above also matched. Other hardware may differ slightly in classifier training.

## Citation

Will be added after publication.

## License

MIT
