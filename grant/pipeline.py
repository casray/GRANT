"""Full GRANT run with the hyperparameter selection described in Sec. S1.

step 1: vote count k and strengths (42 candidates + the observed labels as fallback)
step 2: gate factor gamma
step 3: nu and lr of T for the final classifier
Steps 1 and 2 train the classifier without T. Only validation labels are used for selection.
"""
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from . import balls as gbg
from . import targets as nta
from .classifier import Trainer

VOTE_COUNTS = (4, 8, 16, 32, 64, 128)
STAGES = ((25, 14), (75, 4), (400, 1))    # (epochs, how many go on)
BASE = 'S32_L1.0'    # k=32, all strengths 1; always kept in the first two stages
GAMMAS = (0, .5, 1)
NU = (1e-4, 1e-3, 1e-2, 1e-1)
LR_T = (1e-3, 1e-2, 1e-1)


def settings():
    out = {}
    for k in VOTE_COUNTS:
        for lam in (.25, .5, 1.):
            out[f'S{k}_L{lam}'] = dict(k=k, kind='uniform', strength=lam)
        for agree, conflict in ((0., 1.), (.25, 1.), (1., .25), (1., 0.)):
            out[f'S{k}_G_A{agree}_C{conflict}'] = dict(k=k, kind='split', agree=agree, conflict=conflict)
    return out


def rank(row):
    # val acc, then NLL, then the weaker / coarser setting
    name = row['name']
    order = (0 if name == 'CE' else 1 if '_L' in name else 2, name)
    return (-row['valid_correct']/row['valid_total'], row['valid_nll'], row['mean_lambda'],
            -row['k'], row['best_epoch'], order)


def survivors(rows, count):
    chosen = [row['name'] for row in sorted(rows, key=rank)[:count]]
    if BASE in {row['name'] for row in rows} and BASE not in chosen:
        chosen[-1] = BASE
    return chosen


class Fits:
    # same target -> same run, so each distinct target is trained only once

    def __init__(self, data, weight_decay, device):
        self.data, self.wd, self.device, self.cache = data, weight_decay, device, {}

    def get(self, target, epochs):
        key = target.numpy().tobytes()
        if key not in self.cache:
            self.cache[key] = Trainer(self.data, target, self.wd, self.device)
        return self.cache[key].run(epochs)


def build_balls(data):
    # one tree per dataset/seed, one cut per vote count
    nodes = gbg.build_tree(data['H'].numpy(), data['train'].numpy(), seed=data['seed'])
    return {k: gbg.granular_balls(nodes, k, len(data['H'])) for k in VOTE_COUNTS}


def fit(data, weight_decay, partitions=None, device='cpu', log=print):
    data = dict(data)
    classes, z, train = data['classes'], data['observed'], data['train'].numpy()
    partitions = partitions if partitions is not None else build_balls(data)
    evidence = {k: nta.consensus_targets(z, partitions[k][train], classes) for k in VOTE_COUNTS}
    fits = Fits(data, weight_decay, device)
    own = F.one_hot(z, classes).float()

    # step 1
    grid = settings()
    active, rows = list(grid), []
    for epochs, keep in STAGES:
        rows = []
        for name in active:
            setting = grid[name]
            e = evidence[setting['k']]
            trainer = fits.get(nta.soft_targets(e, setting), epochs)
            rows.append(dict(name=name, k=setting['k'], setting=setting,
                             mean_lambda=float(nta.strengths(e, setting).mean()), **trainer.score_at(epochs)))
        active = survivors(rows, keep) if epochs < 400 else [min(rows, key=rank)['name']]
        log(f'  step 1: {len(rows)} candidates trained to epoch {epochs}')
    fallback = fits.get(own, 400).result()
    rows.append(dict(name='CE', k=32, setting=None, mean_lambda=0., **{key: fallback[key] for key in
                     ('valid_correct', 'valid_nll', 'best_epoch', 'valid_total')}))
    step1 = min(rows, key=rank)
    if step1['setting'] is None:
        target, e = own, evidence[32]
    else:
        e = evidence[step1['k']]
        target = nta.soft_targets(e, step1['setting'])
    log(f"  step 1 selected {step1['name']}")

    # step 2
    closed = nta.gated_nodes(e, target.numpy(), classes)
    candidates = []
    for gamma in GAMMAS:
        gated = nta.apply_gate(target.numpy(), z.numpy(), closed, gamma)
        result = fits.get(gated, 400).result()
        candidates.append(dict(gamma=gamma, target=gated, **result))
    step2 = min(candidates, key=lambda r: (-r['valid_correct'], r['valid_nll'], r['best_epoch'], r['gamma']))
    target = step2['target']
    log(f"  step 2 selected gamma={step2['gamma']} ({int(closed.sum())} gated nodes)")

    # step 3
    final = []
    for i, (nu, lr_t) in enumerate(itertools.product(NU, LR_T)):
        try:
            result = Trainer(data, target, weight_decay, device, transition=dict(nu=nu, lr_T=lr_t)).run().result()
        except FloatingPointError:
            continue
        final.append(dict(candidate=f'C{i:02d}', nu=nu, lr_T=lr_t, **result))
    step3 = min(final, key=lambda r: (-r['valid_correct'], r['valid_nll'], r['best_epoch'], r['candidate']))
    log(f"  step 3 selected nu={step3['nu']}, lr_T={step3['lr_T']}")

    return dict(state=step3['state'], target=target,
                choice=dict(step1=step1['name'], k=step1['k'], setting=step1['setting'], gamma=step2['gamma'],
                            gated_nodes=int(closed.sum()), nu=step3['nu'], lr_T=step3['lr_T'],
                            weight_decay=weight_decay, best_epoch=step3['best_epoch'],
                            valid_accuracy=100*step3['valid_correct']/step3['valid_total']))
