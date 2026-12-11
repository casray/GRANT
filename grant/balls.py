"""Granular ball generation (GBG, Sec. 3.3). Only H and the training mask are used, no labels."""
import heapq

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

MIN_NODES = 8
MIN_TRAIN = 3    # so every training node gets at least 2 votes
MAX_LEAVES = 4096


def _normalize(x):
    x = np.asarray(x, dtype=np.float64)
    scale = np.maximum(np.abs(x).max(1, keepdims=True), np.finfo(float).tiny)
    x = x/scale
    return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), np.finfo(float).tiny)


def build_tree(h, train, seed, max_leaves=MAX_LEAVES, min_nodes=MIN_NODES, min_train=MIN_TRAIN):
    """Candidate tree by recursive 2-means; always split the leaf with the largest SSE drop (eq. 3)."""
    x = _normalize(h)
    train_mask = np.zeros(len(x), bool)
    train_mask[np.asarray(train)] = True
    nodes, leaves, queue = [], set(), []

    def append(members, depth):
        members = np.sort(members)
        delta = x[members]-x[members].mean(0)
        nodes.append(dict(members=members, children=(), depth=depth,
                          train_count=int(train_mask[members].sum()),
                          sse=float(np.einsum('ij,ij->', delta, delta))))
        return len(nodes)-1

    def propose(idx):
        node = nodes[idx]
        members = node['members']
        if len(members) < 2*min_nodes or node['train_count'] < 2*min_train or node['sse'] <= 1e-12:
            return
        labels = KMeans(2, init='k-means++', n_init=10, max_iter=300, algorithm='lloyd',
                        random_state=(seed+idx) % (2**32-1)).fit_predict(x[members])
        parts = [members[labels == i] for i in range(2)]
        if any(len(p) < min_nodes or train_mask[p].sum() < min_train for p in parts):
            return
        parts.sort(key=lambda p: int(p[0]))
        cost = 0.
        for part in parts:
            delta = x[part]-x[part].mean(0)
            cost += np.einsum('ij,ij->', delta, delta)
        gain = node['sse']-cost
        if gain > 1e-12*max(1., node['sse']):
            heapq.heappush(queue, (-gain, int(members[0]), idx, parts))

    # single thread so that k-means gives the same result on every run
    with threadpool_limits(limits=1):
        leaves.add(append(np.arange(len(x)), 0))
        propose(0)
        while queue and len(leaves) < max_leaves:
            _, _, idx, parts = heapq.heappop(queue)
            children = tuple(append(part, nodes[idx]['depth']+1) for part in parts)
            nodes[idx]['children'] = children
            leaves.remove(idx)
            leaves.update(children)
            for j in children:
                propose(j)
    return nodes


def vote_costs(nodes, k):
    # eq. 4: m * |(m-1) - k| / max(m-1, k), m = number of training nodes in the ball
    costs = np.empty(len(nodes), dtype=np.float64)
    for idx, node in enumerate(nodes):
        m = node['train_count']
        costs[idx] = m*abs((m-1)-k)/max(m-1, k)
    return costs


def select_balls(nodes, costs):
    """Algorithm 1: bottom-up, replace a ball by its children if they are cheaper."""
    values = np.asarray(costs, dtype=float).copy()
    split = np.zeros(len(nodes), bool)
    for idx in range(len(nodes)-1, -1, -1):    # children have larger ids than parents
        children = nodes[idx]['children']
        if children:
            total = sum(values[c] for c in children)
            if total < costs[idx]-1e-12*nodes[idx]['train_count']:
                values[idx], split[idx] = total, True
    chosen, stack = [], [0]
    while stack:
        idx = stack.pop()
        if split[idx]:
            stack.extend(reversed(nodes[idx]['children']))
        else:
            chosen.append(idx)
    return chosen


def assignment(nodes, chosen, n_nodes):
    # ball id per node, balls numbered by their first node
    out = np.full(n_nodes, -1, np.int64)
    for ball, leaf in enumerate(sorted(chosen, key=lambda j: int(nodes[j]['members'][0]))):
        out[nodes[leaf]['members']] = ball
    if (out < 0).any():
        raise ValueError('selected balls do not cover all nodes')
    return out


def granular_balls(nodes, k, n_nodes):
    return assignment(nodes, select_balls(nodes, vote_costs(nodes, k)), n_nodes)
