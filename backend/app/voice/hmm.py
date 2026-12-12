"""Diagonal-covariance GMM-HMM, implemented from scratch in log space.

* emissions  b_j(o) = sum_m c_jm N(o; mu_jm, diag(var_jm))
* forward / backward with log-sum-exp, optional end-state constraint (left-to-right models must finish in
  the last state), Viterbi decoding, Baum-Welch (EM) re-estimation over many sequences.
* left-to-right topology: start in state 0, transitions only i->i and i->i+1, must end in state N-1.
  Zero transitions stay exactly zero under EM, so the topology is preserved.
* initialisation: uniform segmentation of every training sequence into N parts + k-means per state.
"""
from __future__ import annotations

import numpy as np

LOG_2PI = float(np.log(2 * np.pi))
NEG_INF = -np.inf


def log(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def logsumexp(a: np.ndarray, axis=None) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        out = np.log(np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)) + m_safe
    return np.squeeze(out, axis=axis) if axis is not None else out.reshape(())


def kmeans(X: np.ndarray, k: int, rng: np.random.Generator, iters: int = 25):
    """k-means++ init + Lloyd iterations. Returns (labels, centers)."""
    n = X.shape[0]
    k = max(1, min(k, n))
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers.append(X[rng.choice(n, p=p)])
    C = np.array(centers, dtype=np.float64)
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        new = d2.argmin(axis=1)
        for j in range(k):
            pts = X[new == j]
            if len(pts):
                C[j] = pts.mean(axis=0)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels, C


class DiagGMMHMM:
    def __init__(self, n_states: int, n_mix: int, topology: str = "left_to_right",
                 var_floor: float = 1e-2, min_weight: float = 1e-4, seed: int = 0):
        if topology not in ("left_to_right", "ergodic"):
            raise ValueError("topology must be left_to_right or ergodic")
        self.N, self.M, self.topology = int(n_states), int(n_mix), topology
        self.var_floor, self.min_weight, self.seed = float(var_floor), float(min_weight), int(seed)
        self.D = None
        self.startprob = self.transmat = self.endprob = None
        self.weights = self.means = self.covars = None

    # ------------------------------------------------------------------ parameters
    def set_params(self, startprob, transmat, weights, means, covars, endprob=None):
        self.startprob = np.asarray(startprob, dtype=np.float64)
        self.transmat = np.asarray(transmat, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.means = np.asarray(means, dtype=np.float64)
        self.covars = np.asarray(covars, dtype=np.float64)
        self.endprob = np.ones(self.N) if endprob is None else np.asarray(endprob, dtype=np.float64)
        self.D = self.means.shape[-1]
        return self

    def to_arrays(self) -> dict:
        return {"startprob": self.startprob, "transmat": self.transmat, "endprob": self.endprob,
                "weights": self.weights, "means": self.means, "covars": self.covars}

    @classmethod
    def from_arrays(cls, a: dict, topology: str = "left_to_right", var_floor: float = 1e-2):
        N, M = a["weights"].shape
        m = cls(N, M, topology=topology, var_floor=var_floor)
        return m.set_params(a["startprob"], a["transmat"], a["weights"], a["means"], a["covars"], a["endprob"])

    # ------------------------------------------------------------------ likelihoods
    def log_component(self, X: np.ndarray) -> np.ndarray:
        """log c_jm + log N(x_t; mu_jm, var_jm)   ->   (T, N, M)."""
        X = np.asarray(X, dtype=np.float64)
        prec = 1.0 / self.covars                                            # (N,M,D)
        # sum_d (x-mu)^2/var  expanded:  x^2.p - 2 x.(mu p) + mu^2.p   (no (T,N,M,D) tensor)
        quad = (X ** 2) @ prec.reshape(-1, self.D).T - 2 * X @ (self.means * prec).reshape(-1, self.D).T
        quad = quad + (self.means ** 2 * prec).sum(-1).reshape(1, -1)
        const = -0.5 * (self.D * LOG_2PI + np.log(self.covars).sum(-1)).reshape(1, -1)
        ll = const - 0.5 * quad
        return ll.reshape(X.shape[0], self.N, self.M) + log(self.weights)[None]

    def log_emission(self, X: np.ndarray) -> np.ndarray:
        return logsumexp(self.log_component(X), axis=2)                      # (T,N)

    def forward(self, logB: np.ndarray) -> np.ndarray:
        T = logB.shape[0]
        logA = log(self.transmat)
        alpha = np.empty((T, self.N))
        alpha[0] = log(self.startprob) + logB[0]
        for t in range(1, T):
            alpha[t] = logsumexp(alpha[t - 1][:, None] + logA, axis=0) + logB[t]
        return alpha

    def backward(self, logB: np.ndarray) -> np.ndarray:
        T = logB.shape[0]
        logA = log(self.transmat)
        beta = np.empty((T, self.N))
        beta[-1] = log(self.endprob)
        for t in range(T - 2, -1, -1):
            beta[t] = logsumexp(logA + (logB[t + 1] + beta[t + 1])[None, :], axis=1)
        return beta

    def score(self, X: np.ndarray) -> float:
        """log P(X | model) (with the end-state constraint)."""
        alpha = self.forward(self.log_emission(X))
        return float(logsumexp(alpha[-1] + log(self.endprob)))

    def viterbi(self, X: np.ndarray):
        """Most likely state path and its log probability."""
        logB = self.log_emission(X)
        T = logB.shape[0]
        logA = log(self.transmat)
        delta = np.empty((T, self.N))
        psi = np.zeros((T, self.N), dtype=int)
        delta[0] = log(self.startprob) + logB[0]
        for t in range(1, T):
            cand = delta[t - 1][:, None] + logA
            psi[t] = cand.argmax(axis=0)
            delta[t] = cand[psi[t], np.arange(self.N)] + logB[t]
        final = delta[-1] + log(self.endprob)
        path = np.zeros(T, dtype=int)
        path[-1] = int(final.argmax())
        for t in range(T - 1, 0, -1):
            path[t - 1] = psi[t, path[t]]
        return path, float(final.max())

    # ------------------------------------------------------------------ training
    def init_from_sequences(self, seqs: list[np.ndarray]):
        rng = np.random.default_rng(self.seed)
        self.D = seqs[0].shape[1]
        N, M = self.N, self.M
        if self.topology == "left_to_right":
            buckets = [[] for _ in range(N)]
            lens = []
            for X in seqs:
                bounds = np.linspace(0, len(X), N + 1).astype(int)
                for j in range(N):
                    buckets[j].append(X[bounds[j]:bounds[j + 1]])
                lens.append(len(X) / N)
            stay = float(np.clip(1.0 - 1.0 / max(np.mean(lens), 1.5), 0.3, 0.95))
            A = np.zeros((N, N))
            for j in range(N - 1):
                A[j, j], A[j, j + 1] = stay, 1 - stay
            A[N - 1, N - 1] = 1.0
            start = np.zeros(N); start[0] = 1.0
            end = np.zeros(N); end[N - 1] = 1.0
            frames = [np.vstack(b) for b in buckets]
        else:
            allX = np.vstack(seqs)
            labels, _ = kmeans(allX, N, rng)
            frames = [allX[labels == j] if np.any(labels == j) else allX for j in range(N)]
            A = np.full((N, N), 1.0 / N)
            start = np.full(N, 1.0 / N)
            end = np.ones(N)
        W = np.zeros((N, M)); MU = np.zeros((N, M, self.D)); VAR = np.zeros((N, M, self.D))
        gvar = np.maximum(np.vstack(seqs).var(axis=0), self.var_floor)
        for j in range(N):
            F = frames[j]
            labels, C = kmeans(F, M, rng)
            for m in range(M):
                pts = F[labels == m] if m < C.shape[0] else F[:0]
                if len(pts) >= 2:
                    W[j, m] = len(pts)
                    MU[j, m] = pts.mean(axis=0)
                    VAR[j, m] = np.maximum(pts.var(axis=0), self.var_floor)
                else:                         # empty cluster: a perturbed copy of the state mean
                    W[j, m] = 1.0
                    MU[j, m] = F.mean(axis=0) + 0.1 * rng.standard_normal(self.D) * np.sqrt(gvar)
                    VAR[j, m] = gvar
        W = W / W.sum(axis=1, keepdims=True)
        return self.set_params(start, A, W, MU, VAR, end)

    def _estep(self, X: np.ndarray):
        logC = self.log_component(X)                                         # (T,N,M)
        logB = logsumexp(logC, axis=2)
        alpha, beta = self.forward(logB), self.backward(logB)
        ll = float(logsumexp(alpha[-1] + log(self.endprob)))
        if not np.isfinite(ll):
            return None
        gamma = alpha + beta - ll                                            # (T,N)
        with np.errstate(invalid="ignore"):
            logpost = gamma[:, :, None] + logC - logB[:, :, None]           # (T,N,M)
        logpost = np.where(np.isfinite(logpost), logpost, NEG_INF)
        post = np.exp(logpost)
        logA = log(self.transmat)
        xi = alpha[:-1, :, None] + logA[None] + (logB[1:] + beta[1:])[:, None, :] - ll
        trans = np.exp(logsumexp(xi, axis=0)) if len(X) > 1 else np.zeros((self.N, self.N))
        return ll, np.exp(gamma[0]), trans, post

    def fit(self, seqs: list[np.ndarray], n_iter: int = 20, tol: float = 1e-4, init: bool = True) -> list[float]:
        """Baum-Welch. Returns the total training log-likelihood before each M-step plus the final one."""
        seqs = [np.asarray(s, dtype=np.float64) for s in seqs]
        if self.topology == "left_to_right":
            seqs = [s for s in seqs if len(s) >= self.N]
        if not seqs:
            raise ValueError("No training sequence is long enough for this model.")
        if init or self.means is None:
            self.init_from_sequences(seqs)
        n_frames = sum(len(s) for s in seqs)
        history: list[float] = []
        for _ in range(n_iter):
            total, stats = self._accumulate(seqs)
            history.append(total)
            if len(history) > 1 and abs(history[-1] - history[-2]) < tol * n_frames:
                break
            self._mstep(*stats)
        history.append(self._accumulate(seqs)[0])
        return history

    def _accumulate(self, seqs):
        N, M, D = self.N, self.M, self.D
        total = 0.0
        start = np.zeros(N); trans = np.zeros((N, N))
        occ = np.zeros((N, M)); s1 = np.zeros((N, M, D)); s2 = np.zeros((N, M, D))
        for X in seqs:
            r = self._estep(X)
            if r is None:
                continue
            ll, g0, xi, post = r
            total += ll
            start += g0; trans += xi
            occ += post.sum(axis=0)
            P = post.reshape(len(X), -1)
            s1 += (P.T @ X).reshape(N, M, D)
            s2 += (P.T @ (X ** 2)).reshape(N, M, D)
        return total, (start, trans, occ, s1, s2)

    def _mstep(self, start, trans, occ, s1, s2):
        if self.topology == "ergodic" and start.sum() > 0:
            self.startprob = start / start.sum()
        rows = trans.sum(axis=1, keepdims=True)
        self.transmat = np.where(rows > 0, trans / np.where(rows > 0, rows, 1), self.transmat)
        ok = occ > 1e-3
        safe = np.where(ok, occ, 1.0)[..., None]
        mu = s1 / safe
        var = np.maximum(s2 / safe - mu ** 2, self.var_floor)
        self.means = np.where(ok[..., None], mu, self.means)
        self.covars = np.where(ok[..., None], var, self.covars)
        state_occ = occ.sum(axis=1, keepdims=True)
        w = np.where(state_occ > 0, occ / np.where(state_occ > 0, state_occ, 1), self.weights)
        w = np.maximum(w, self.min_weight)
        self.weights = w / w.sum(axis=1, keepdims=True)
