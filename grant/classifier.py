"""Linear classifier on frozen H, optionally with a transition matrix T (eq. 13).

Full batch, Adam with lr 0.01, 400 epochs. We keep the epoch with the best validation
accuracy (earliest on ties).
"""
import math

import torch
import torch.nn.functional as F

EPOCHS = 400
LR = .01


class Transition(torch.nn.Module):
    # same parameterization as VolMinNet: rows of I + sigmoid(theta) * (1 - I), normalized

    def __init__(self, classes, nu, init):
        super().__init__()
        self.theta = torch.nn.Parameter(-init*torch.ones(classes, classes))
        self.register_buffer('identity', torch.eye(classes))
        self.register_buffer('off_diagonal', 1.-torch.eye(classes))
        self.nu = nu

    def forward(self):
        return F.normalize(self.identity+self.theta.sigmoid()*self.off_diagonal, p=1, dim=1)


def _hard(target):
    return bool(torch.all((target == 0) | (target == 1)))


class Trainer:
    # run() can be called again with a larger epoch count to continue training

    def __init__(self, data, target, weight_decay, device, transition=None):
        self.h = data['H'].to(device)
        self.train, self.valid = data['train'].to(device), data['valid'].to(device)
        self.valid_y = data['valid_y'].to(device)
        self.target = target.to(device)
        self.hard = _hard(target)
        classes = data['classes']
        with torch.random.fork_rng(devices=[]):
            self.model = torch.nn.Linear(self.h.shape[1], classes)
        self.model = self.model.to(device)
        self.model.load_state_dict(data['initial'])
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LR, weight_decay=weight_decay)
        self.T, self.optimizer_T = None, None
        if transition is not None:
            # theta = -ln(C-2) gives 0.5 on the diagonal of the initial T
            self.T = Transition(classes, transition['nu'], math.log(classes-2)).to(device)
            self.optimizer_T = torch.optim.Adam(self.T.parameters(), lr=transition['lr_T'], weight_decay=0.)
        self.epoch = 0
        self.history = []    # (val correct, val nll) per epoch
        self.best = dict(correct=-1, epoch=0, nll=None, state=None)

    def loss(self, logits):
        if self.T is None:
            return -(self.target*logits.log_softmax(1)).sum(1).mean()
        matrix = self.T()
        log_noisy = (logits.softmax(1)@matrix).log()
        nll = (F.nll_loss(log_noisy, self.target.argmax(1)) if self.hard
               else -(self.target*log_noisy).sum(1).mean())
        return nll+self.T.nu*torch.linalg.slogdet(matrix).logabsdet

    def run(self, until=EPOCHS):
        while self.epoch < until:
            self.optimizer.zero_grad()
            if self.T is not None:
                self.optimizer_T.zero_grad()
            loss = self.loss(self.model(self.h[self.train]))
            if not torch.isfinite(loss):
                raise FloatingPointError('loss is nan/inf')
            loss.backward()
            if self.T is not None:
                self.optimizer_T.step()
            self.optimizer.step()
            self.epoch += 1
            with torch.no_grad():
                logits = self.model(self.h[self.valid])
                correct = int((logits.argmax(1) == self.valid_y).sum())
                nll = float(F.cross_entropy(logits, self.valid_y))
            self.history.append((correct, nll))
            if correct > self.best['correct']:
                self.best = dict(correct=correct, epoch=self.epoch, nll=nll,
                                 state={k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()})
        return self

    def score_at(self, epoch):
        # best val record within the first `epoch` epochs
        rows = self.history[:epoch]
        best = max(range(len(rows)), key=lambda i: (rows[i][0], -i))
        return dict(valid_correct=rows[best][0], valid_nll=rows[best][1], best_epoch=best+1,
                    valid_total=len(self.valid_y))

    def result(self):
        return dict(valid_correct=self.best['correct'], valid_nll=self.best['nll'],
                    best_epoch=self.best['epoch'], valid_total=len(self.valid_y), state=self.best['state'])


def predict(h, state, device='cpu'):
    with torch.random.fork_rng(devices=[]):
        layer = torch.nn.Linear(h.shape[1], state['weight'].shape[0])
    layer = layer.to(device)
    layer.load_state_dict(state)
    with torch.no_grad():
        return layer(h.to(device)).softmax(1).cpu()
