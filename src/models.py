"""Predictors for next-sample V2V beam selection.

Every model exposes ``fit(Xtr, ytr, meta_tr)`` and ``scores(X, meta) -> (N, 256)``
so that top-K accuracy, calibration, and the physical-layer metrics are computed
identically for all of them.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

B_A, A, B = 64, 4, 256


def _expand(proba, classes, n_cls=B):
    """Map a classifier's proba over observed classes onto the full codebook."""
    out = np.zeros((len(proba), n_cls))
    out[:, classes.astype(int)] = proba
    return out


class Persistence:
    """Predict the beam that is currently in use; rank neighbours around it.

    This is the operating point a tracker must beat: it costs nothing and uses
    only the decision the receiver has already made.
    """
    name = "Persistence"

    def fit(self, X, y, meta):
        return self

    def scores(self, X, meta):
        b_prev = meta["b_prev"]
        grid = np.arange(B)[None, :]
        d = np.abs(grid - b_prev[:, None])
        # same-face neighbours rank ahead of equidistant other-face beams
        same_face = (grid // B_A) == (b_prev // B_A)[:, None]
        return -(d.astype(float) + (~same_face) * 0.5)


class MarkovOffset:
    """Empirical P(b_{t+1} | b_t) factorised into face transition x in-array offset."""
    name = "Markov offset"

    def fit(self, X, y, meta):
        a_prev, i_prev = meta["a_prev"], meta["i_prev"]
        a_next, i_next = y // B_A, y % B_A
        self.face_T = np.ones((A, A))
        np.add.at(self.face_T, (a_prev, a_next), 1.0)
        self.face_T /= self.face_T.sum(1, keepdims=True)

        off = ((i_next - i_prev + B_A // 2) % B_A) - B_A // 2
        self.off_hist = np.ones(B_A)
        np.add.at(self.off_hist, off + B_A // 2, 1.0)
        self.off_hist /= self.off_hist.sum()
        return self

    def scores(self, X, meta):
        a_prev, i_prev = meta["a_prev"], meta["i_prev"]
        n = len(a_prev)
        out = np.zeros((n, B))
        grid_i = np.arange(B_A)
        for a in range(A):
            off = ((grid_i[None, :] - i_prev[:, None] + B_A // 2) % B_A)
            p_in = self.off_hist[off]
            out[:, a * B_A:(a + 1) * B_A] = self.face_T[a_prev, a][:, None] * p_in
        return out


class AoALUT:
    """Model-based baseline: relative bearing -> beam, via a trained lookup table.

    This is the classical geometric mapping used before learned trackers: the
    transmitter's angle in the receiver frame indexes the codebook directly.
    """
    name = "AoA LUT"

    def __init__(self, n_bins=180):
        self.n_bins = n_bins

    def _bin(self, meta):
        # bearing at t (causal) -- meta['bearing'] is at t+1, so recompute from X
        br = self._bearing_from_X
        return br

    def fit(self, X, y, meta, bearing_tr=None):
        br = bearing_tr
        idx = np.clip(((br + 180.0) / 360.0 * self.n_bins).astype(int),
                      0, self.n_bins - 1)
        self.table = np.ones((self.n_bins, B)) * 1e-6
        np.add.at(self.table, (idx, y), 1.0)
        self.table /= self.table.sum(1, keepdims=True)
        return self

    def scores(self, X, meta, bearing=None):
        idx = np.clip(((bearing + 180.0) / 360.0 * self.n_bins).astype(int),
                      0, self.n_bins - 1)
        return self.table[idx]


class SkWrap:
    """Wrapper around a scikit-learn classifier over the 256-beam label."""

    def __init__(self, est, name):
        self.est, self.name = est, name

    def fit(self, X, y, meta):
        self.sc = StandardScaler().fit(X)
        self.est.fit(self.sc.transform(X), y)
        return self

    def scores(self, X, meta):
        p = self.est.predict_proba(self.sc.transform(X))
        return _expand(p, self.est.classes_)


def assemble_scores(p_face, p_delta, i_prev):
    """Combine a face posterior and an in-array *offset* posterior into p(b).

    The refinement head predicts the offset d = (i_{t+H} - i_t) mod 64 rather
    than an absolute in-array index, which is the natural parameterisation for
    a tracker: the receiver already knows i_t.
    """
    n = len(i_prev)
    out = np.zeros((n, B))
    rows = np.arange(n)
    for a in range(A):
        base = a * B_A
        for d in range(B_A):
            out[rows, base + (i_prev + d) % B_A] += p_face[:, a] * p_delta[:, d]
    return out


class ResidualSk:
    """Face classifier + offset classifier, both scikit-learn, combined via p(a)p(d)."""

    def __init__(self, face_est, delta_est, name):
        self.face_est, self.delta_est, self.name = face_est, delta_est, name

    def fit(self, X, y, meta, y_a=None, y_i=None):
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        d = (y_i - meta["i_prev"]) % B_A
        self.face_est.fit(Xs, y_a)
        self.delta_est.fit(Xs, d)
        return self

    def scores(self, X, meta):
        Xs = self.sc.transform(X)
        pa = _expand(self.face_est.predict_proba(Xs), self.face_est.classes_, A)
        pd_ = _expand(self.delta_est.predict_proba(Xs), self.delta_est.classes_,
                      B_A)
        return assemble_scores(pa, pd_, meta["i_prev"])


def make_rf(seed):
    return SkWrap(RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, n_jobs=-1,
        random_state=seed), "Random forest (flat)")


def make_rf_residual(seed):
    return ResidualSk(
        RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1,
                               random_state=seed),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                               random_state=seed),
        "Random forest (residual)")


def make_knn(seed, k=15):
    return SkWrap(KNeighborsClassifier(n_neighbors=k, weights="distance",
                                       n_jobs=-1), "kNN")


# --------------------------------------------------------------------------
# neural models
# --------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def set_determinism(seed):
    """Pin every RNG and kernel choice that affects a training run.

    This must be called *before* the network is constructed: weight
    initialisation draws from the global generator, so seeding afterwards
    leaves the initial weights dependent on whatever ran earlier in the
    process.  Multithreaded CPU kernels also accumulate in a nondeterministic
    order, which moved top-1 by up to 1.2 points between identical runs, so the
    thread count is pinned too.
    """
    import random
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


class MLPBase:
    epochs, bs, lr, wd = 40, 256, 1e-3, 1e-4

    def _train_loop(self, net, Xtr, targets, Xva, targets_va, loss_fn, seed):
        torch = _torch()
        dev = "cpu"
        net = net.to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
        tgt_t = [torch.tensor(t, dtype=torch.long) for t in targets]
        Xva_t = torch.tensor(Xva, dtype=torch.float32)
        tgt_va = [torch.tensor(t, dtype=torch.long) for t in targets_va]

        n = len(Xtr_t)
        best, best_state, patience = np.inf, None, 0
        g = torch.Generator().manual_seed(seed)
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, self.bs):
                j = perm[s:s + self.bs]
                opt.zero_grad()
                out = net(Xtr_t[j])
                loss = loss_fn(out, [t[j] for t in tgt_t])
                loss.backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                vl = loss_fn(net(Xva_t), tgt_va).item()
            if vl < best - 1e-4:
                best, patience = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                patience += 1
                if patience >= 8:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net


class MLPSingle(MLPBase):
    """Single-task baseline: one 256-way softmax over the flat codebook."""
    name = "MLP single task"

    def __init__(self, seed=0, hidden=256):
        self.seed, self.hidden = seed, hidden

    def fit(self, X, y, meta, Xva=None, yva=None):
        torch = _torch()
        set_determinism(self.seed)
        self.sc = StandardScaler().fit(X)
        Xs, Xv = self.sc.transform(X), self.sc.transform(Xva)
        net = torch.nn.Sequential(
            torch.nn.Linear(Xs.shape[1], self.hidden), torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.ReLU(),
            torch.nn.Linear(self.hidden, B))
        ce = torch.nn.CrossEntropyLoss()

        def loss_fn(out, tg):
            return ce(out, tg[0])

        self.net = self._train_loop(net, Xs, [y], Xv, [yva], loss_fn, self.seed)
        return self

    def scores(self, X, meta):
        torch = _torch()
        with torch.no_grad():
            o = self.net(torch.tensor(self.sc.transform(X), dtype=torch.float32))
            return torch.softmax(o, 1).numpy()


class MTLFactorised(MLPBase):
    """Joint model: shared trunk, 4-way face head and 64-way refinement head.

    Implements the factorisation p(b) = p(a) p(d | a) of the overall beam
    index, where a is the array face and d the in-array offset from the beam
    currently in use.  The face decomposition is exactly how the dataset's own
    ``unit1_overall-beam`` label is constructed, which the audit verifies holds
    on every one of the 112,196 samples.
    """
    name = "MTL factorised (ours)"

    def __init__(self, seed=0, hidden=256, lam_a=1.0, lam_i=1.0):
        self.seed, self.hidden = seed, hidden
        self.lam_a, self.lam_i = lam_a, lam_i

    def fit(self, X, y_a, y_i, Xva, ya_va, yi_va, i_prev=None, i_prev_va=None):
        torch = _torch()
        set_determinism(self.seed)
        self.sc = StandardScaler().fit(X)
        Xs, Xv = self.sc.transform(X), self.sc.transform(Xva)

        class Net(torch.nn.Module):
            def __init__(s, d, h):
                super().__init__()
                s.trunk = torch.nn.Sequential(
                    torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                    torch.nn.Linear(h, h), torch.nn.ReLU())
                s.head_a = torch.nn.Linear(h, A)
                s.head_i = torch.nn.Linear(h + A, B_A)   # refinement sees the face

            def forward(s, x):
                z = s.trunk(x)
                la = s.head_a(z)
                pa = torch.softmax(la, 1)
                li = s.head_i(torch.cat([z, pa], 1))
                return la, li

        ce = torch.nn.CrossEntropyLoss()

        def loss_fn(out, tg):
            la, li = out
            return self.lam_a * ce(la, tg[0]) + self.lam_i * ce(li, tg[1])

        d_tr = (y_i - i_prev) % B_A
        d_va = (yi_va - i_prev_va) % B_A
        net = Net(Xs.shape[1], self.hidden)
        self.net = self._train_loop(net, Xs, [y_a, d_tr], Xv, [ya_va, d_va],
                                    loss_fn, self.seed)
        return self

    def heads(self, X):
        torch = _torch()
        with torch.no_grad():
            la, li = self.net(torch.tensor(self.sc.transform(X),
                                           dtype=torch.float32))
            return torch.softmax(la, 1).numpy(), torch.softmax(li, 1).numpy()

    def scores(self, X, meta):
        pa, pd_ = self.heads(X)
        return assemble_scores(pa, pd_, meta["i_prev"])


PER_LAG = ("range", "bear_sin", "bear_cos", "inbeam", "inbeam_sin", "inbeam_cos",
           "arr0", "arr1", "arr2", "arr3")


def sequence_layout(names, t_x=5):
    """Split the flat feature vector into a per-lag sequence and static features.

    Returns (seq_idx, static_idx): seq_idx is a (t_x, len(PER_LAG)) array of
    column indices ordered oldest lag first, so the GRU reads the window
    forwards in time; static_idx holds the once-per-window features (rates,
    drift, per-face power), which are concatenated after the recurrence.
    """
    pos = {n: i for i, n in enumerate(names)}
    seq_idx = np.array([[pos[f"{f}_lag{lag}"] for f in PER_LAG]
                        for lag in range(t_x - 1, -1, -1)])
    used = set(seq_idx.ravel())
    static_idx = np.array([i for i in range(len(names)) if i not in used])
    return seq_idx, static_idx


class GRUFactorised(MLPBase):
    """Recurrent version of the factorised residual predictor.

    A GRU reads the five-step window as a sequence of per-lag features (range,
    bearing, in-array beam, active face), its final hidden state is joined with
    the once-per-window features, and the same face and offset heads as
    ``MTLFactorised`` produce p(a) and p(d).  This is the temporal-model baseline
    a reviewer would ask for: it can learn dynamics across the window rather than
    treating the lags as independent inputs.
    """
    name = "GRU factorised"

    def __init__(self, names, seed=0, hidden=128, lr=None):
        self.seed, self.hidden = seed, hidden
        if lr is not None:
            self.lr = lr
        self.seq_idx, self.static_idx = sequence_layout(names)

    def fit(self, X, y_a, y_i, Xva, ya_va, yi_va, i_prev=None, i_prev_va=None):
        torch = _torch()
        set_determinism(self.seed)
        self.sc = StandardScaler().fit(X)
        Xs, Xv = self.sc.transform(X), self.sc.transform(Xva)
        seq_idx = torch.tensor(self.seq_idx, dtype=torch.long)
        static_idx = torch.tensor(self.static_idx, dtype=torch.long)
        n_step, n_seq = self.seq_idx.shape
        n_static = len(self.static_idx)

        class Net(torch.nn.Module):
            def __init__(s, h):
                super().__init__()
                s.gru = torch.nn.GRU(n_seq, h, batch_first=True)
                s.static = torch.nn.Sequential(
                    torch.nn.Linear(n_static, 64), torch.nn.ReLU())
                s.trunk = torch.nn.Sequential(
                    torch.nn.Linear(h + 64, 256), torch.nn.ReLU(),
                    torch.nn.Dropout(0.1))
                s.head_a = torch.nn.Linear(256, A)
                s.head_i = torch.nn.Linear(256 + A, B_A)

            def forward(s, x):
                seq = x[:, seq_idx]                       # (N, T, F)
                _, hT = s.gru(seq)
                z = s.trunk(torch.cat([hT[-1], s.static(x[:, static_idx])], 1))
                la = s.head_a(z)
                li = s.head_i(torch.cat([z, torch.softmax(la, 1)], 1))
                return la, li

        ce = torch.nn.CrossEntropyLoss()

        def loss_fn(out, tg):
            la, li = out
            return ce(la, tg[0]) + ce(li, tg[1])

        d_tr = (y_i - i_prev) % B_A
        d_va = (yi_va - i_prev_va) % B_A
        self.net = self._train_loop(Net(self.hidden), Xs, [y_a, d_tr], Xv,
                                    [ya_va, d_va], loss_fn, self.seed)
        return self

    def heads(self, X):
        torch = _torch()
        with torch.no_grad():
            la, li = self.net(torch.tensor(self.sc.transform(X),
                                           dtype=torch.float32))
            return torch.softmax(la, 1).numpy(), torch.softmax(li, 1).numpy()

    def scores(self, X, meta):
        pa, pd_ = self.heads(X)
        return assemble_scores(pa, pd_, meta["i_prev"])


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def topk_acc(scores, y, k):
    idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    return float(np.mean((idx == y[:, None]).any(axis=1)))


def topk_beams(scores, k):
    idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    row = np.arange(len(scores))[:, None]
    order = np.argsort(-scores[row, idx], axis=1)
    return idx[row, order]


def ece(scores, y, n_bins=15):
    p = scores / np.maximum(scores.sum(1, keepdims=True), 1e-12)
    conf = p.max(1)
    pred = p.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)
