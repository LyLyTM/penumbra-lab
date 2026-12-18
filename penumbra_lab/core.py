"""Toy simulation of Penumbra shadow-key mass certificates for sparse attention.

Model
-----
Keys live in semantic clusters (Gaussian centres + isotropic noise), queries
are aligned to one cluster.  Scores are ``s = q.k / sqrt(d)`` and attention
mass is the softmax over ``s``.  A *certificate* at level ``tau`` is a set
``E`` of keys computed exactly such that the kept mass is provably >= tau,
using only upper bounds ``ub_i >= s_i`` for skipped keys:

    sum_{i not in E} exp(ub_i) <= (1 - tau) / tau * sum_{i in E} exp(s_i)

Bound families compared:

* oracle      -- ub = s (smallest possible exact set by true score);
* shadow(b)   -- per-key b-bit symmetric quantization ``k_hat`` plus the
                 stored error norm: ``ub = q.k_hat/sqrt(d) +
                 ||q|| * ||k - k_hat|| / sqrt(d)`` (Cauchy-Schwarz);
* tree(m)     -- chunk summary: every key in a chunk of ``m`` shares
                 ``ub = q.centroid/sqrt(d) + ||q|| * max_radius / sqrt(d)``;
* point(b)    -- unsound: select by the shadow point estimate as if exact;
* zbound(b,z) -- probabilistic: ``ub = q.k_hat/sqrt(d) + z * sigma`` with
                 ``sigma = ||q|| * ||k-k_hat|| / d`` (the std of ``q.e``
                 for a random error direction, after the 1/sqrt(d) scale).
                 The deterministic shadow bound is z = sqrt(d).

Selection is greedy by descending ``ub`` (take the key whose bound term is
largest), which is the natural branch-and-bound order; a brute-force check
on small N measures its suboptimality.
"""
from __future__ import annotations

import itertools

import numpy as np


# --------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------

def gen_keys_queries(n=4096, d=64, clusters=64, share=0.5, nq=32,
                     qscale=2.0, qnoise=0.5, seed=0):
    """Clustered keys (unit per-coordinate variance) and aligned queries.

    ``share`` is the fraction of key variance carried by the cluster centre;
    queries point along one centre (scaled by ``qscale``) plus noise.
    Returns (K, Q, labels).
    """
    r = np.random.default_rng(seed)
    centers = r.normal(size=(clusters, d)) * np.sqrt(share)
    labels = r.integers(0, clusters, n)
    K = centers[labels] + r.normal(size=(n, d)) * np.sqrt(1.0 - share)
    qc = r.integers(0, clusters, nq)
    Q = (centers[qc] / np.sqrt(share)
         + r.normal(size=(nq, d)) * qnoise) * qscale
    return K, Q, labels


def scores(K, Q):
    return Q @ K.T / np.sqrt(K.shape[1])


# --------------------------------------------------------------------------
# Quantization / shadow keys
# --------------------------------------------------------------------------

def quantize_keys(K, bits, clip=1.0):
    """Per-key symmetric uniform quantization.

    ``clip`` < 1 shrinks the range to ``clip * max|k|`` (clipping outliers);
    the stored error norm is always the true ``||k - k_hat||`` so the
    certificate stays sound for any clip.  Returns (K_hat, err_norm).
    """
    mx = np.abs(K).max(axis=1, keepdims=True) * clip
    levels = 2 ** (bits - 1)
    step = mx / (levels - 0.5)
    K_hat = np.clip(np.round(K / step), -levels, levels - 1) * step
    err = np.linalg.norm(K - K_hat, axis=1)
    return K_hat, err


def shadow_ub(K, Q, bits, clip=1.0, z=None):
    """Upper bounds from shadow keys.  ``z=None`` -> deterministic Cauchy
    bound; otherwise the z-sigma probabilistic bound."""
    d = K.shape[1]
    K_hat, err = quantize_keys(K, bits, clip=clip)
    base = Q @ K_hat.T / np.sqrt(d)
    qn = np.linalg.norm(Q, axis=1, keepdims=True)
    if z is None:
        return base + qn * err / np.sqrt(d)
    return base + z * qn * err / d


def point_est(K, Q, bits, clip=1.0):
    """Shadow point estimates (no error term): unsound as bounds."""
    K_hat, _ = quantize_keys(K, bits, clip=clip)
    return Q @ K_hat.T / np.sqrt(K.shape[1])


def tree_ub(K, Q, labels, chunk=64, semantic=True, seed=0):
    """Chunk-summary bounds: one bound shared by every key in a chunk.

    ``semantic=True`` groups keys by cluster label (best case for a tree);
    otherwise chunks are random contiguous groups.
    """
    n, d = K.shape
    if semantic:
        order = np.argsort(labels, kind="stable")
    else:
        order = np.random.default_rng(seed).permutation(n)
    ub = np.empty((Q.shape[0], n))
    qn = np.linalg.norm(Q, axis=1)
    for c0 in range(0, n, chunk):
        idx = order[c0:c0 + chunk]
        cen = K[idx].mean(axis=0)
        rad = np.linalg.norm(K[idx] - cen, axis=1).max()
        ub[:, idx] = ((Q @ cen) / np.sqrt(d) + qn * rad / np.sqrt(d))[:, None]
    return ub


# --------------------------------------------------------------------------
# Certificate selection
# --------------------------------------------------------------------------

def certify(s, ub, tau):
    """Greedy-by-ub exact set for one query row.

    Returns (k, true_kept_mass, certified) where k = |E|.  ``certified``
    is False only if even E = everything fails (cannot happen for tau<1
    since the skipped sum is then 0; kept for safety).
    """
    order = np.argsort(-ub)
    so, uo = s[order], ub[order]
    m = so.max()
    es = np.exp(so - m)
    eu = np.exp(uo - m)
    cum_e = np.cumsum(es)
    suf_u = np.concatenate([np.cumsum(eu[::-1])[::-1], [0.0]])
    ratio = (1.0 - tau) / tau
    ok = suf_u[1:] <= ratio * cum_e
    if ok.any():
        k = int(np.argmax(ok)) + 1
        certified = True
    else:
        k, certified = len(s), False
    true_mass = float(cum_e[k - 1] / es.sum()) if k else 0.0
    return k, true_mass, certified


def certify_rows(S, UB, tau):
    """Mean exact fraction / true kept mass / violation rate over rows."""
    ks, masses = [], []
    for i in range(S.shape[0]):
        k, mass, _ = certify(S[i], UB[i], tau)
        ks.append(k / S.shape[1])
        masses.append(mass)
    masses = np.array(masses)
    return {
        "exact_frac": float(np.mean(ks)),
        "true_mass": float(masses.mean()),
        "violation_rate": float(np.mean(masses < tau - 1e-12)),
        "min_mass": float(masses.min()),
    }


def brute_force_min_k(s, ub, tau):
    """Exact minimum |E| by enumeration (small N only)."""
    n = len(s)
    m = s.max()
    es, eu = np.exp(s - m), np.exp(ub - m)
    ratio = (1.0 - tau) / tau
    for k in range(n + 1):
        for E in itertools.combinations(range(n), k):
            kept = es[list(E)].sum() if k else 0.0
            skipped = eu.sum() - (eu[list(E)].sum() if k else 0.0)
            if skipped <= ratio * kept:
                return k
    return n


def optimal_k(s, ub, tau):
    """Exact minimum |E| without enumeration.

    The certificate inequality rearranges to
    ``sum_{i in E} (exp(ub_i) + r*exp(s_i)) >= sum_all exp(ub_i)`` with
    ``r = (1-tau)/tau``, so for each k the best E is the top-k by
    ``exp(ub_i) + r*exp(s_i)``.  (Uses true s_i: an oracle selection key,
    since s_i is unknown before exact computation -- but exp(lb_i) from the
    shadow lower bound is a usable proxy.)
    """
    r = (1.0 - tau) / tau
    m = s.max()
    es, eu = np.exp(s - m), np.exp(ub - m)
    order = np.argsort(-(eu + r * es))
    cum_e = np.cumsum(es[order])
    suf_u = np.concatenate([np.cumsum(eu[order][::-1])[::-1], [0.0]])
    ok = suf_u[1:] <= r * cum_e
    return int(np.argmax(ok)) + 1 if ok.any() else len(s)


def exact_set(s, ub, tau):
    order = np.argsort(-ub)
    k, _, _ = certify(s, ub, tau)
    return set(order[:k].tolist())


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------

def cauchy_slack(d=64, trials=4000, seed=0):
    """|q.e| / (||q|| ||e||) for random directions: ~ 1/sqrt(d)."""
    r = np.random.default_rng(seed)
    q = r.normal(size=(trials, d))
    e = r.normal(size=(trials, d))
    cos = np.abs(np.sum(q * e, axis=1)) / (
        np.linalg.norm(q, axis=1) * np.linalg.norm(e, axis=1))
    return {
        "mean": float(cos.mean()),
        "p50": float(np.median(cos)),
        "p99": float(np.quantile(cos, 0.99)),
        "inv_sqrt_d": 1.0 / np.sqrt(d),
    }


def stale_shadow(K, Q, bits, drift, tau=0.9, seed=0, inflate=False):
    """Shadow built from K, then keys drift by per-coordinate noise ``drift``
    (relative to unit key coordinates) before the query arrives.

    The certificate uses the stale shadow/error norm; with ``inflate=True``
    the stored error norm is padded by the expected drift norm
    ``drift*sqrt(d)`` (a triangle-inequality pad if the drift norm were
    bounded by that).  Returns certify_rows stats against drifted scores.
    """
    r = np.random.default_rng(seed)
    d = K.shape[1]
    K_hat, err = quantize_keys(K, bits)
    if inflate:
        err = err + drift * np.sqrt(d)
    qn = np.linalg.norm(Q, axis=1, keepdims=True)
    ub = Q @ K_hat.T / np.sqrt(d) + qn * err / np.sqrt(d)
    K2 = K + r.normal(size=K.shape) * drift
    return certify_rows(scores(K2, Q), ub, tau)


def batch_union(K, Q, bits, tau=0.9):
    """Per-row exact fraction vs union of exact sets across the batch
    (what a shared-tile kernel would have to compute)."""
    S = scores(K, Q)
    UB = shadow_ub(K, Q, bits)
    sets = [exact_set(S[i], UB[i], tau) for i in range(Q.shape[0])]
    per_row = float(np.mean([len(x) for x in sets]) / K.shape[0])
    union = len(set().union(*sets)) / K.shape[0] if sets else 0.0
    return {"per_row": per_row, "union": float(union)}


def output_error(K, Q, V, bits, tau=0.9):
    """Relative output error when skipped keys contribute nothing and the
    kept softmax is renormalised (standard sparse-attention semantics)."""
    S = scores(K, Q)
    UB = shadow_ub(K, Q, bits)
    errs = []
    for i in range(Q.shape[0]):
        w = np.exp(S[i] - S[i].max())
        w /= w.sum()
        E = sorted(exact_set(S[i], UB[i], tau))
        w2 = np.zeros_like(w)
        w2[E] = w[E] / w[E].sum()
        out, out2 = w @ V, w2 @ V
        errs.append(np.linalg.norm(out - out2) / np.linalg.norm(out))
    return float(np.mean(errs))
