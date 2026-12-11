"""Run GRANT and report test accuracy / Macro-F1.

    python run_grant.py --dataset cora --seed 0 --noise pair0.4
    python run_grant.py --dataset all --seed all --noise pair0.3 pair0.4 pair0.45
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from grant import data as gdata
from grant.classifier import predict
from grant.pipeline import build_balls, fit

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Run GRANT and report test accuracy / Macro-F1.')
    parser.add_argument('--dataset', nargs='+', default=['cora'], help="dataset names or 'all'")
    parser.add_argument('--seed', nargs='+', default=['0'], help="0, 1, 2 or 'all'")
    parser.add_argument('--noise', nargs='+', default=['pair0.4'], choices=gdata.NOISE)
    parser.add_argument('--data-dir', default=str(ROOT/'data'))
    parser.add_argument('--out-dir', default=str(ROOT/'outputs'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    datasets = gdata.DATASETS if args.dataset == ['all'] else args.dataset
    seeds = (0, 1, 2) if args.seed == ['all'] else [int(s) for s in args.seed]
    weight_decay = json.loads((ROOT/'configs/weight_decay.json').read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset in datasets:
        for seed in seeds:
            partitions = None
            for noise in args.noise:
                print(f'{dataset} seed {seed} {noise}')
                run = gdata.load(args.data_dir, dataset, seed, noise)
                if partitions is None:
                    # balls don't depend on the labels, so build them once and cache
                    cache = out/f'balls_{dataset}_seed{seed}.pt'
                    if cache.exists():
                        partitions = {int(k): v.numpy() for k, v in torch.load(cache, weights_only=True).items()}
                    else:
                        partitions = build_balls(run)
                        torch.save({str(k): torch.from_numpy(v) for k, v in partitions.items()}, cache)
                model = fit(run, weight_decay[dataset][seed], partitions, args.device)
                prediction = predict(run['H'], model['state'], args.device)[run['test']].argmax(1).numpy()
                truth = run['test_y'].numpy()
                row = dict(dataset=dataset, seed=seed, noise=noise,
                           accuracy=100*float(np.mean(prediction == truth)),
                           macro_f1=100*float(f1_score(truth, prediction, labels=np.arange(run['classes']),
                                                       average='macro', zero_division=0)),
                           **model['choice'])
                print(f"  test acc {row['accuracy']:.2f}, macro-F1 {row['macro_f1']:.2f}")
                rows.append(row)
                (out/'results.json').write_text(json.dumps(rows, indent=1))
    if len(rows) > 1:
        print('\nmean over %d runs: acc %.2f, macro-F1 %.2f'
              % (len(rows), np.mean([r['accuracy'] for r in rows]), np.mean([r['macro_f1'] for r in rows])))


if __name__ == '__main__':
    main()
