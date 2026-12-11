"""Splits, label noise and loading of the released representations."""
from pathlib import Path

import numpy as np
import torch

DATASETS = ('cora', 'citeseer', 'corafull', 'coauthorcs', 'amazonphoto', 'amazoncomputers')
NOISE = ('pair0.3', 'pair0.4', 'pair0.45', 'uniform0.6')


def split_indices(n_nodes, seed, train=.2, valid=.1, test=.7):
    # 20/10/70 split as in NoisyGL
    rng = np.random.RandomState(int(seed))
    remaining = np.arange(int(n_nodes))
    train_index = rng.choice(remaining, int(n_nodes*train), replace=False)
    remaining = np.setdiff1d(remaining, train_index)
    valid_index = rng.choice(remaining, int(n_nodes*valid), replace=False)
    remaining = np.setdiff1d(remaining, valid_index)
    test_index = rng.choice(remaining, int(n_nodes*test), replace=False)
    return train_index, valid_index, test_index


def transition(classes, rate, kind):
    # pair noise: class i -> class i-1
    if kind == 'uniform':
        t = np.float64(rate)/np.float64(classes-1)*np.ones((classes, classes))
        np.fill_diagonal(t, (np.float64(1.)-np.float64(rate))*np.ones(classes))
        d = np.arange(classes)
        # keep this correction as is, the sampled labels depend on it
        t[d, d] = t[d, d]+1.-t.sum(axis=0)
        return t
    if kind == 'pair':
        t = (1-rate)*np.eye(classes)
        t[np.arange(classes), (np.arange(classes)-1) % classes] = rate
        return t
    raise ValueError('unknown noise type: '+kind)


def sample_noise(clean, t, seed):
    rng = np.random.RandomState(seed)
    return np.array([int(np.flatnonzero(rng.multinomial(1, t[int(y)], 1)[0])[0]) for y in clean], dtype=np.int64)


def parse_noise(name):
    kind = 'pair' if name.startswith('pair') else 'uniform'
    return kind, float(name[len(kind):])


def initial_head(dim, classes, seed):
    # all methods start from the same weights for a given seed
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layer = torch.nn.Linear(dim, classes)
        return {k: v.detach().clone() for k, v in layer.state_dict().items()}


def load(data_dir, dataset, seed, noise):
    """Load H and y from data/<dataset>_seed<seed>.pt and build the split and noisy labels.

    Test labels are only used for the final score.
    """
    record = torch.load(Path(data_dir)/f'{dataset}_seed{seed}.pt', map_location='cpu', weights_only=True)
    h, y, classes = record['H'].float(), record['y'].long(), int(record['classes'])
    train, valid, test = (torch.as_tensor(i, dtype=torch.long) for i in split_indices(len(y), seed))
    kind, rate = parse_noise(noise)
    observed = torch.from_numpy(sample_noise(y[train].numpy(), transition(classes, rate, kind), seed))
    return dict(H=h, classes=classes, seed=seed, train=train, valid=valid, test=test, observed=observed,
                valid_y=y[valid], test_y=y[test], initial=initial_head(h.shape[1], classes, seed))
