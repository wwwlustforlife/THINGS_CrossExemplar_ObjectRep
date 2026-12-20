# -*- coding: utf-8 -*-
"""公共纯 NumPy/Pandas 核函数、交叉验证、对偶 PLS、RDM/Mantel 与统计检验核心库。"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            digest.update(blk)
    return digest.hexdigest()

def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def kfold_indices(n_samples: int, n_splits: int = 5, shuffle: bool = True, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    indices = np.random.RandomState(seed).permutation(n_samples) if shuffle else np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    folds, cur = [], 0
    for fs in fold_sizes:
        te = indices[cur : cur + fs]
        tr = np.concatenate([indices[:cur], indices[cur + fs :]])
        folds.append((tr, te))
        cur += fs
    return folds

def preprocess_center_only(X_tr: np.ndarray, X_te: np.ndarray):
    valid = X_tr.std(axis=0, ddof=0) >= 1e-12
    xt, xe = X_tr[:, valid], X_te[:, valid]
    m = xt.mean(axis=0, keepdims=True)
    return xt - m, xe - m, valid

def center_kernel(K_tr: np.ndarray, K_te_tr: np.ndarray, trace_norm: bool = False):
    rm, cm, gm = K_tr.mean(1, keepdims=True), K_tr.mean(0, keepdims=True), float(K_tr.mean())
    K_tr_c = 0.5 * ((K_tr - rm - cm + gm) + (K_tr - rm - cm + gm).T)
    K_te_c = K_te_tr - K_te_tr.mean(1, keepdims=True) - cm + gm
    if trace_norm:
        sc = max(float(np.trace(K_tr_c)) / max(K_tr_c.shape[0], 1), 1e-12)
        K_tr_c, K_te_c = K_tr_c / sc, K_te_c / sc
    return K_tr_c, K_te_c

def pairwise_sq_dists(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    sq_x = np.sum(X * X, axis=1, keepdims=True)
    if Y is None:
        d2 = sq_x + sq_x.T - 2.0 * (X @ X.T)
        np.fill_diagonal(d2, 0.0)
    else:
        sq_y = np.sum(Y * Y, axis=1, keepdims=True)
        d2 = sq_x + sq_y.T - 2.0 * (X @ Y.T)
    return np.maximum(d2, 0.0)

def build_rbf_kernel(D2_tr: np.ndarray, D2_te_tr: np.ndarray, bw_mult: float = 1.0, trace_norm: bool = True):
    tri = D2_tr[np.triu_indices(D2_tr.shape[0], k=1)]
    pos = tri[tri > 1e-12]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    gamma = 1.0 / (bw_mult * med)
    return center_kernel(np.exp(-gamma * D2_tr), np.exp(-gamma * D2_te_tr), trace_norm=trace_norm)

def compute_corr_rdm(X: np.ndarray) -> np.ndarray:
    Xw = X - X.mean(axis=0, keepdims=True)
    Xc = Xw - Xw.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("存在跨列零方差行，无法计算相关距离 RDM")
    Xn = Xc / norms
    rdm = 1.0 - np.clip(Xn @ Xn.T, -1.0, 1.0)
    np.fill_diagonal(rdm, 0.0)
    return rdm

def pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac, bc = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(np.dot(ac, bc) / denom) if denom >= 1e-15 else 0.0

def mantel_test(rdm1: np.ndarray, rdm2: np.ndarray, n_perm: int = 1000, seed: int = 42) -> dict[str, float]:
    n = rdm1.shape[0]
    tri = np.triu_indices(n, k=1)
    u1, u2 = rdm1[tri], rdm2[tri]
    u1_c, u2_m = u1 - u1.mean(), float(u2.mean())
    u2_c = u2 - u2_m
    denom = float(np.linalg.norm(u1_c) * np.linalg.norm(u2_c))
    if denom < 1e-15:
        return {"r": 0.0, "p": 1.0, "z": 0.0, "null_max": 0.0}
    obs = float(np.dot(u1_c, u2_c) / denom)
    u1_scaled = u1_c / denom
    rdm2_c = rdm2 - u2_m
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = float(np.dot(u1_scaled, rdm2_c[np.ix_(p, p)][tri]))
    return {
        "r": obs,
        "p": float((np.sum(null >= obs) + 1.0) / (n_perm + 1.0)),
        "z": float((obs - null.mean()) / max(float(null.std(ddof=0)), 1e-12)),
        "null_max": float(null.max()),
    }

def bh_fdr(p_vals: np.ndarray) -> np.ndarray:
    p = np.asarray(p_vals, dtype=np.float64)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out

def eigh_psd(K: np.ndarray, tol: float = 1e-10):
    ev, ec = np.linalg.eigh(0.5 * (K + K.T))
    ev, ec = ev[::-1], ec[:, ::-1]
    keep = ev > (tol * ev[0]) if len(ev) > 0 and ev[0] > 0 else np.zeros(len(ev), dtype=bool)
    return ev[keep], ec[:, keep]

def fit_dual_pls_gxy(W_x: np.ndarray, P_x_inv_sqrt: np.ndarray, K_y_tr: np.ndarray, n_dims: int):
    G_xy = W_x.T @ K_y_tr @ W_x
    ev, A = eigh_psd(G_xy)
    k = min(n_dims, len(ev))
    S = np.sqrt(ev[:k])
    A_k = A[:, :k]
    return P_x_inv_sqrt @ A_k, W_x @ (A_k / np.maximum(S, 1e-12)[None, :]), S

def fit_dual_rcca(lx: np.ndarray, Px: np.ndarray, ly: np.ndarray, Py: np.ndarray, reg: float, k: int):
    """仅用于 Stage 3 Step 2 的 Linear CV-rCCA vs RBF CV-KCCA 流形对比检验。"""
    wx, wy = np.sqrt(lx / (lx + reg)), np.sqrt(ly / (ly + reg))
    A, S, Bt = np.linalg.svd((wx[:, None] * (Px.T @ Py)) * wy[None, :], full_matrices=False)
    k = min(k, len(S))
    dx, dy = np.sqrt(lx * (lx + reg)), np.sqrt(ly * (ly + reg))
    return Px @ (A[:, :k] / dx[:, None]), Py @ (Bt[:k, :].T / dy[:, None]), S[:k]

def procrustes_align_weights(U_ref: np.ndarray, V_ref: np.ndarray, U_cur: np.ndarray, V_cur: np.ndarray):
    Un_ref = U_ref / max(float(np.linalg.norm(U_ref)), 1e-12)
    Vn_ref = V_ref / max(float(np.linalg.norm(V_ref)), 1e-12)
    Un_cur = U_cur / max(float(np.linalg.norm(U_cur)), 1e-12)
    Vn_cur = V_cur / max(float(np.linalg.norm(V_cur)), 1e-12)
    C = (Un_cur.T @ Un_ref) + (Vn_cur.T @ Vn_ref)
    if U_ref.shape[1] == 1:
        s = 1.0 if C[0, 0] >= 0.0 else -1.0
        return np.array([[s]], dtype=np.float64), float(0.5 * s * C[0, 0])
    P, _, Qt = np.linalg.svd(C, full_matrices=False)
    R = P @ Qt
    return R, float(0.5 * np.trace(R.T @ C))

def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_bin = np.asarray(y_true) > 0.5
    n_pos, n_neg = int(np.sum(y_bin)), int(len(y_bin) - np.sum(y_bin))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(y_score).rank(method="average").to_numpy(dtype=np.float64)
    return (float(np.sum(ranks[y_bin])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
