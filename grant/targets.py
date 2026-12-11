"""Soft targets from the labels inside each ball (NTA, Sec. 3.4)."""
import numpy as np
import torch
import torch.nn.functional as F


def consensus_targets(observed, balls, classes):
    """Votes and consensus for every training node.

    observed: noisy labels of the training nodes, balls: ball id of each training node.
    'target' is the full-strength target, i.e. lambda_n = 1.
    """
    z = torch.as_tensor(observed).long().cpu()
    own = F.one_hot(z, classes).float()
    _, ball = torch.unique(torch.as_tensor(balls).long().cpu(), sorted=True, return_inverse=True)
    w = own.new_zeros((int(ball.max())+1, classes)).index_add_(0, ball, own)
    votes = w[ball]-own    # drop the node's own label
    n_votes = votes.sum(1)
    r = votes/n_votes.clamp_min(1).unsqueeze(1)    # eq. 6
    top, label = votes.max(1)
    alpha = ((top/n_votes.clamp_min(1)-1/classes)/(1-1/classes)).clamp(0, 1)    # eq. 8
    alpha = torch.where(n_votes >= 2, alpha, 0.)
    tie = (votes == top.unsqueeze(1)).sum(1) > 1
    half = torch.where(tie, 0., .5)
    q = (1-half.unsqueeze(1))*r+half.unsqueeze(1)*F.one_hot(label, classes)    # eq. 7
    target = (1-alpha.unsqueeze(1))*own+alpha.unsqueeze(1)*q
    counts = votes.numpy().astype(np.float64)
    return dict(target=target.numpy().astype(np.float64), observed=z.numpy(),
                own=np.eye(classes, dtype=np.float64)[z.numpy()], winner=counts.argmax(1),
                tie=tie.numpy(), n_votes=n_votes.numpy().astype(np.float64))


def strengths(evidence, setting):
    # uniform: one lambda for all nodes
    # split: lambda+ if the consensus agrees with z_n, lambda- if not, 1 on ties
    if setting['kind'] == 'uniform':
        return np.full(len(evidence['own']), setting['strength'])
    agree = evidence['winner'] == evidence['observed']
    return np.where(evidence['tie'], 1., np.where(agree, setting['agree'], setting['conflict']))


def soft_targets(evidence, setting):
    # t_n = (1 - lambda_n * alpha_n) e_z + lambda_n * alpha_n q_n
    lam = strengths(evidence, setting)
    target = evidence['own']+lam[:, None]*(evidence['target']-evidence['own'])
    return torch.from_numpy(target.astype(np.float32))


def gated_nodes(evidence, target, classes):
    """Nodes hit by the direction gate: conflicting, corrected, and b_n > f_n (eq. 12)."""
    z, label = evidence['observed'], evidence['winner']
    conflict = (evidence['n_votes'] >= 2) & ~evidence['tie'] & (label != z)
    corrected = np.max(np.abs(np.asarray(target)-np.eye(classes)[z]), axis=1) > 1e-7
    flips = np.zeros((classes, classes), np.int64)    # F[consensus, observed]
    np.add.at(flips, (label[conflict], z[conflict]), 1)
    f = np.zeros(len(z), np.int64)
    b = np.zeros(len(z), np.int64)
    f[conflict] = flips[label[conflict], z[conflict]]-1
    b[conflict] = flips[z[conflict], label[conflict]]
    score = np.ones(len(z))
    score[conflict] = (f[conflict]+1)/(f[conflict]+b[conflict]+2)    # < .5 iff b > f
    return conflict & corrected & (score < .5)


def apply_gate(target, observed, closed, gamma):
    # eps -> gamma * eps on the gated nodes, direction kept
    target = np.asarray(target)
    out = target.copy()
    if gamma != 1:
        own = np.eye(target.shape[1], dtype=target.dtype)[np.asarray(observed)[closed]]
        out[closed] = own+gamma*(target[closed]-own)
    return torch.from_numpy(out)
