# -*- coding: utf-8 -*-
"""
06_stage3_structure.py — 跨被试 + 跨图片独立结构辨识（无 rCCA、不与旧版对齐）
包含：
  1. 全 15 组对照配对 (6 跨图 + 6 同图 + 3 同人跨图) 全局 RDM (720/592/128) 与 k-NN 局部重合度
  2. 全部 6 组跨被试+跨图片配对 + 对照配对的 CV-PLS (300 perms + BH-FDR) 独立定轴，及 6 组内部 1D/2D Procrustes 对齐共识
  3. 跨图主配对 (sub01_A vs sub02_B) 非线性流形检验 (含 Unit-L2 消融) 与扣除线性轴后 k-NN
  4. 双门槛离散聚类 (Ward + KMeans) 与非高斯体检 (Hopkins + Kurtosis)
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
sys.path.insert(0, str(ROOT / "scripts"))

import project_config as cfg
from core_utils import (
    bh_fdr,
    build_rbf_kernel,
    center_kernel,
    compute_corr_rdm,
    eigh_psd,
    fit_dual_pls_gxy,
    fit_dual_rcca,
    kfold_indices,
    mantel_test,
    pairwise_sq_dists,
    pearson_1d,
    preprocess_center_only,
    procrustes_align_weights,
    save_json,
)

FIG_DIR = cfg.RES_S3_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_DIMS_PLS = 10
N_PERM_PLS = 300
N_PERM_NONLIN = 150
DELTA_THRESH = 0.01
BW_MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]
KCCA_LAMS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
N_PERM_ARI = 1000
N_GAUSS_SIM = 200


def can_use_gram_fast(Y: np.ndarray, n_tr: int) -> bool:
    if Y.shape[1] == 0: return False
    Ys = np.sort(Y, axis=0)
    return float(np.min(Ys[n_tr - 1 :] - Ys[: Y.shape[0] - n_tr + 1])) > 1e-8


def knn_overlap_test(rdm1: np.ndarray, rdm2: np.ndarray, ks=(5, 10, 20, 50), n_perm=1000, seed=42):
    n = rdm1.shape[0]
    d1, d2 = rdm1.copy(), rdm2.copy()
    np.fill_diagonal(d1, np.inf); np.fill_diagonal(d2, np.inf)
    o1, o2 = np.argsort(d1, axis=1), np.argsort(d2, axis=1)
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(n) for _ in range(n_perm)]
    rows_idx = np.arange(n)[:, None]
    out = []
    for k in ks:
        M1, M2 = np.zeros((n, n)), np.zeros((n, n))
        M1[rows_idx, o1[:, :k]] = 1.0; M2[rows_idx, o2[:, :k]] = 1.0
        obs = float(np.sum(M1 * M2) / (n * k))
        null = np.array([float(np.sum(M1 * M2[np.ix_(p, p)]) / (n * k)) for p in perms])
        nm, nsd = float(null.mean()), float(null.std(ddof=0))
        out.append({
            "k": int(k), "observed_overlap": obs, "null_mean": nm,
            "enrichment_ratio": float(obs / max(nm, 1e-12)),
            "z_score": float((obs - nm) / max(nsd, 1e-12)),
            "p_one_sided": float((np.sum(null >= obs) + 1.0) / (n_perm + 1.0)),
        })
    qs = bh_fdr(np.array([r["p_one_sided"] for r in out]))
    for r, q in zip(out, qs): r["fdr_q"] = float(q)
    return out


def extract_knn5_pairs(X1, X2, concepts):
    rdm1, rdm2 = compute_corr_rdm(X1), compute_corr_rdm(X2)
    d1, d2 = rdm1.copy(), rdm2.copy()
    np.fill_diagonal(d1, np.inf); np.fill_diagonal(d2, np.inf)
    o1, o2 = np.argsort(d1, axis=1)[:, :5], np.argsort(d2, axis=1)[:, :5]
    s1, s2 = [set(o1[i].tolist()) for i in range(720)], [set(o2[i].tolist()) for i in range(720)]
    hits = []
    for i in range(720):
        for j in (s1[i] & s2[i]):
            rk1 = int(np.where(o1[i] == j)[0][0]) + 1
            rk2 = int(np.where(o2[i] == j)[0][0]) + 1
            hits.append({
                "anchor": str(concepts[i]), "neighbor": str(concepts[j]),
                "rank_a": rk1, "rank_b": rk2, "rank_sum": rk1 + rk2,
                "avg_rdm_dist": round(0.5 * (rdm1[i, j] + rdm2[i, j]), 4),
                "mutual_top5": (i in s1[j]) and (i in s2[j]),
            })
    return pd.DataFrame(hits).sort_values(["rank_sum", "avg_rdm_dist"]).reset_index(drop=True)


def run_cv_pls_cached(roi: str, tag: str, X_raw: np.ndarray, Y_raw: np.ndarray, n_perm: int = N_PERM_PLS, seed: int = 42):
    c_json = cfg.CACHE_S3_DIR / f"pls_{roi}_{tag}.json"
    c_npz = cfg.CACHE_S3_DIR / f"pls_{roi}_{tag}.npz"
    if c_json.is_file() and c_npz.is_file():
        print(f"  ⏭️ [{roi.upper()} | {tag}] 检测到 PLS 缓存，跳过")
        with open(c_json, "r", encoding="utf-8") as f:
            return json.load(f), dict(np.load(c_npz))

    X_use = X_raw[:, X_raw.std(0) > 1e-12]
    Y_use = Y_raw[:, Y_raw.std(0) > 1e-12]
    n = X_use.shape[0]
    folds = kfold_indices(n, n_splits=cfg.N_OUTER, shuffle=True, seed=seed)
    use_fast = can_use_gram_fast(Y_use, min(len(tr) for tr, _ in folds))
    G_Y = (Y_use @ Y_use.T) if use_fast else None

    fold_r = np.zeros((cfg.N_OUTER, N_DIMS_PLS))
    cache_x, raw_tx, raw_ty, u_list, v_list = [], [], [], [], []
    for f_i, (tr, te) in enumerate(folds):
        Zx_tr, Zx_te, vx = preprocess_center_only(X_use[tr], X_use[te])
        Zy_tr, Zy_te, vy = preprocess_center_only(Y_use[tr], Y_use[te])
        lx, Px = eigh_psd(Zx_tr @ Zx_tr.T)
        W_x, P_x_inv = Px * np.sqrt(lx)[None, :], Px / np.sqrt(lx)[None, :]
        al, bt_p, _ = fit_dual_pls_gxy(W_x, P_x_inv, Zy_tr @ Zy_tr.T, N_DIMS_PLS)
        Kx_te, Ky_te = Zx_te @ Zx_tr.T, Zy_te @ Zy_tr.T
        tx, ty = Kx_te @ al, Ky_te @ bt_p
        for d in range(tx.shape[1]):
            fold_r[f_i, d] = pearson_1d(tx[:, d], ty[:, d])
        Uf, Vf = np.zeros((X_use.shape[1], tx.shape[1])), np.zeros((Y_use.shape[1], ty.shape[1]))
        Uf[vx], Vf[vy] = Zx_tr.T @ al, Zy_tr.T @ bt_p
        raw_tx.append(tx); raw_ty.append(ty); u_list.append(Uf); v_list.append(Vf)
        cache_x.append((tr, te, W_x, P_x_inv, Kx_te))

    obs_r = fold_r.mean(axis=0)
    rng = np.random.default_rng(seed)
    null_r = np.zeros((n_perm, N_DIMS_PLS))
    t0 = time.perf_counter()
    for p_i in range(n_perm):
        perm = rng.permutation(n)
        rf = np.zeros((cfg.N_OUTER, N_DIMS_PLS))
        for f_i, (tr, te, W_x, P_x_inv, Kx_te) in enumerate(cache_x):
            if use_fast and G_Y is not None:
                ptr, pte = perm[tr], perm[te]
                Ky_tr, Ky_te = center_kernel(G_Y[np.ix_(ptr, ptr)], G_Y[np.ix_(pte, ptr)], trace_norm=False)
            else:
                Yp = Y_use[perm]
                Zy_tr, Zy_te, _ = preprocess_center_only(Yp[tr], Yp[te])
                Ky_tr, Ky_te = Zy_tr @ Zy_tr.T, Zy_te @ Zy_tr.T
            al, bt_p, _ = fit_dual_pls_gxy(W_x, P_x_inv, Ky_tr, N_DIMS_PLS)
            tx, ty = Kx_te @ al, Ky_te @ bt_p
            for d in range(tx.shape[1]):
                rf[f_i, d] = pearson_1d(tx[:, d], ty[:, d])
        null_r[p_i] = rf.mean(axis=0)
        if (p_i + 1) % 100 == 0 or (p_i + 1) == n_perm:
            print(f"    [{roi.upper()} | {tag}] perm {p_i+1}/{n_perm} ({time.perf_counter()-t0:.1f}s)", flush=True)

    p_vals = np.array([(np.sum(null_r[:, d] >= obs_r[d]) + 1.0) / (n_perm + 1.0) for d in range(N_DIMS_PLS)])
    q_vals = bh_fdr(p_vals)
    k_sig = 0
    for d in range(N_DIMS_PLS):
        if q_vals[d] < 0.05 and obs_r[d] > 0.0:
            k_sig += 1
        else:
            break

    k_save = max(k_sig, 1)
    oof_s1, oof_s2 = np.zeros((n, k_save)), np.zeros((n, k_save))
    U_ref, V_ref = u_list[0][:, :k_save], v_list[0][:, :k_save]
    for f_i, (_, te) in enumerate(folds):
        tx, ty = raw_tx[f_i][:, :k_save], raw_ty[f_i][:, :k_save]
        if f_i == 0:
            oof_s1[te], oof_s2[te] = tx, ty
        else:
            R, _ = procrustes_align_weights(U_ref, V_ref, u_list[f_i][:, :k_save], v_list[f_i][:, :k_save])
            oof_s1[te], oof_s2[te] = tx @ R, ty @ R
    s1z = (oof_s1 - oof_s1.mean(0, keepdims=True)) / np.maximum(oof_s1.std(0, keepdims=True), 1e-12)
    s2z = (oof_s2 - oof_s2.mean(0, keepdims=True)) / np.maximum(oof_s2.std(0, keepdims=True), 1e-12)
    shared = 0.5 * (s1z + s2z)

    meta = {
        "roi": roi, "tag": tag, "k_sig": int(k_sig),
        "obs_r": [float(x) for x in obs_r], "null_95": [float(x) for x in np.percentile(null_r, 95, axis=0)],
        "p_vals": [float(x) for x in p_vals], "fdr_q": [float(x) for x in q_vals],
    }
    np.savez_compressed(c_npz, shared=shared.astype(np.float32), oof_s1=oof_s1.astype(np.float32), oof_s2=oof_s2.astype(np.float32))
    save_json(meta, c_json)
    return meta, {"shared": shared, "oof_s1": oof_s1, "oof_s2": oof_s2}


# ------------------------------------------------------------------------------
# Step 2 工具: 非线性流形 + Unit-L2 消融 + 扣除线性轴后 k-NN
# ------------------------------------------------------------------------------
def row_unit_l2(Z): return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
def excess_kurtosis(x):
    xc = x - x.mean(); sd = float(xc.std(ddof=0))
    return float(np.mean((xc / sd) ** 4) - 3.0) if sd > 1e-12 else 0.0

def _deflate_pls_primal(Zx_tr, Zx_te, Zy_tr, Zy_te, k_pls, unit_l2=False):
    if k_pls > 0:
        Kx_r, Kx_t = Zx_tr @ Zx_tr.T, Zx_te @ Zx_tr.T
        Ky_r, Ky_t = Zy_tr @ Zy_tr.T, Zy_te @ Zy_tr.T
        lx, Px = eigh_psd(Kx_r)
        ap, bp, _ = fit_dual_pls_gxy(Px * np.sqrt(lx)[None, :], Px / np.sqrt(lx)[None, :], Ky_r, k_pls)
        for Zt, Ze, Kt, Ke, w in [(Zx_tr, Zx_te, Kx_r, Kx_t, ap), (Zy_tr, Zy_te, Ky_r, Ky_t, bp)]:
            Tt, Te = Kt @ w, Ke @ w
            Ut, St, Vtt = np.linalg.svd(Tt, full_matrices=False)
            kp = St > (1e-10 * St[0]) if len(St) > 0 and St[0] > 0 else np.zeros(len(St), dtype=bool)
            if np.any(kp):
                P_t = (Vtt[kp].T * (1.0 / St[kp])[None, :]) @ (Ut[:, kp].T @ Zt)
                Zt_d, Ze_d = Zt - Tt @ P_t, Ze - Te @ P_t
            else:
                Zt_d, Ze_d = Zt, Ze
            m = Zt_d.mean(0, keepdims=True)
            if Zt is Zx_tr: Zx_tr_d, Zx_te_d = Zt_d - m, Ze_d - m
            else: Zy_tr_d, Zy_te_d = Zt_d - m, Ze_d - m
        Zx_tr, Zx_te, Zy_tr, Zy_te = Zx_tr_d, Zx_te_d, Zy_tr_d, Zy_te_d
    if unit_l2:
        Zx_tr, Zx_te = row_unit_l2(Zx_tr), row_unit_l2(Zx_te)
        Zy_tr, Zy_te = row_unit_l2(Zy_tr), row_unit_l2(Zy_te)
    return Zx_tr, Zx_te, Zy_tr, Zy_te

def _eval_kcca_inner(in_cache, lam):
    return float(np.mean([pearson_1d((Kxi_v @ fit_dual_rcca(lxi, Pxi, lyi, Pyi, lam, 1)[0])[:, 0], (Kyi_v @ fit_dual_rcca(lxi, Pxi, lyi, Pyi, lam, 1)[1])[:, 0]) for lxi, Pxi, Kxi_v, lyi, Pyi, Kyi_v in in_cache]))

def run_manifold_check_cached(roi, state_name, X_raw, Y_raw, k_pls, unit_l2, n_perm=N_PERM_NONLIN, seed=42):
    c_json = cfg.CACHE_S3_DIR / f"manifold_{roi}_{state_name}.json"
    if c_json.is_file():
        print(f"  ⏭️ [{roi.upper()} | {state_name}] 检测到流形缓存，跳过")
        with open(c_json, "r", encoding="utf-8") as f:
            return json.load(f)

    X_use, Y_use = X_raw[:, X_raw.std(0) > 1e-12], Y_raw[:, Y_raw.std(0) > 1e-12]
    n = X_use.shape[0]
    folds = kfold_indices(n, cfg.N_OUTER, True, seed)
    lin_r, rbf_r, bws, cache = [], [], [], []

    for f_i, (tr, te) in enumerate(folds):
        Zx_tr0, Zx_te0, _ = preprocess_center_only(X_use[tr], X_use[te])
        Zy_tr0, Zy_te0, _ = preprocess_center_only(Y_use[tr], Y_use[te])
        Zx_tr, Zx_te, Zy_tr, Zy_te = _deflate_pls_primal(Zx_tr0, Zx_te0, Zy_tr0, Zy_te0, k_pls, unit_l2=unit_l2)
        Kx_d, Kx_td = Zx_tr @ Zx_tr.T, Zx_te @ Zx_tr.T
        Ky_d, Ky_td = Zy_tr @ Zy_tr.T, Zy_te @ Zy_tr.T
        D2x_d, D2x_td = pairwise_sq_dists(Zx_tr), pairwise_sq_dists(Zx_te, Zx_tr)
        D2y_d, D2y_td = pairwise_sq_dists(Zy_tr), pairwise_sq_dists(Zy_te, Zy_tr)

        in_f = kfold_indices(len(tr), cfg.N_INNER, True, seed + f_i + 1)
        in_lin = [( *eigh_psd(center_kernel(Kx_d[np.ix_(itr,itr)], Kx_d[np.ix_(iva,itr)], True)[0]), center_kernel(Kx_d[np.ix_(itr,itr)], Kx_d[np.ix_(iva,itr)], True)[1],
                    *eigh_psd(center_kernel(Ky_d[np.ix_(itr,itr)], Ky_d[np.ix_(iva,itr)], True)[0]), center_kernel(Ky_d[np.ix_(itr,itr)], Ky_d[np.ix_(iva,itr)], True)[1] ) for itr, iva in in_f]
        best_lin = max(KCCA_LAMS, key=lambda lm: _eval_kcca_inner(in_lin, lm))

        best_rbf, bsc = (1.0, 1.0), -np.inf
        for bw in BW_MULTS:
            in_rbf = [( *eigh_psd(build_rbf_kernel(D2x_d[np.ix_(itr,itr)], D2x_d[np.ix_(iva,itr)], bw, True)[0]), build_rbf_kernel(D2x_d[np.ix_(itr,itr)], D2x_d[np.ix_(iva,itr)], bw, True)[1],
                        *eigh_psd(build_rbf_kernel(D2y_d[np.ix_(itr,itr)], D2y_d[np.ix_(iva,itr)], bw, True)[0]), build_rbf_kernel(D2y_d[np.ix_(itr,itr)], D2y_d[np.ix_(iva,itr)], bw, True)[1] ) for itr, iva in in_f]
            for lm in KCCA_LAMS:
                sc = _eval_kcca_inner(in_rbf, lm)
                if sc > bsc: bsc, best_rbf = sc, (bw, lm)

        Kx_ln, Kx_ltn = center_kernel(Kx_d, Kx_td, True); Ky_ln, Ky_ltn = center_kernel(Ky_d, Ky_td, True)
        lxl, Pxl = eigh_psd(Kx_ln); lyl, Pyl = eigh_psd(Ky_ln)
        al, bt, _ = fit_dual_rcca(lxl, Pxl, lyl, Pyl, best_lin, 1)
        lin_r.append(pearson_1d((Kx_ltn @ al)[:, 0], (Ky_ltn @ bt)[:, 0]))

        bw_m, rbf_lm = best_rbf; bws.append(bw_m)
        Kx_rn, Kx_rtn = build_rbf_kernel(D2x_d, D2x_td, bw_m, True); Ky_rn, Ky_rtn = build_rbf_kernel(D2y_d, D2y_td, bw_m, True)
        lxr, Pxr = eigh_psd(Kx_rn); lyr, Pyr = eigh_psd(Ky_rn)
        ar, br, _ = fit_dual_rcca(lxr, Pxr, lyr, Pyr, rbf_lm, 1)
        rbf_r.append(pearson_1d((Kx_rtn @ ar)[:, 0], (Ky_rtn @ br)[:, 0]))
        cache.append((tr, te, Zx_tr0, Zx_te0, lxl, Pxl, Kx_ltn, lxr, Pxr, Kx_rtn, best_lin, bw_m, rbf_lm))

    obs_lin, obs_rbf = float(np.mean(lin_r)), float(np.mean(rbf_r))
    obs_delta = obs_rbf - obs_lin
    if obs_delta <= DELTA_THRESH:
        res = {"roi": roi, "state": state_name, "unit_l2": unit_l2, "bws": str(bws), "linear_r1": obs_lin, "rbf_r1": obs_rbf, "delta": obs_delta, "rbf_p": None, "delta_p": None, "perm_status": f"skipped_delta_le_{DELTA_THRESH}"}
        print(f"  [{roi.upper()} | {state_name}] Lin={obs_lin:.4f}, RBF={obs_rbf:.4f}, delta={obs_delta:+.4f} (跳过置换), bws={bws}")
    else:
        print(f"  [{roi.upper()} | {state_name}] Lin={obs_lin:.4f}, RBF={obs_rbf:.4f}, delta={obs_delta:+.4f} -> 运行 {n_perm} 次置换...")
        rng = np.random.default_rng(seed)
        null_l, null_r = np.zeros(n_perm), np.zeros(n_perm)
        for pi in range(n_perm):
            Yp = Y_use[rng.permutation(n)]
            rl, rr = [], []
            for tr, te, Zx_tr0, Zx_te0, lxl, Pxl, Kx_ltn, lxr, Pxr, Kx_rtn, blm, bwm, rlm in cache:
                Zy_tr0, Zy_te0, _ = preprocess_center_only(Yp[tr], Yp[te])
                if k_pls > 0:
                    Zx_tr, Zx_te, Zy_tr, Zy_te = _deflate_pls_primal(Zx_tr0, Zx_te0, Zy_tr0, Zy_te0, k_pls, unit_l2=unit_l2)
                    Kx_ln, Kx_ltn_p = center_kernel(Zx_tr @ Zx_tr.T, Zx_te @ Zx_tr.T, True); lxl_p, Pxl_p = eigh_psd(Kx_ln)
                    Kx_rn, Kx_rtn_p = build_rbf_kernel(pairwise_sq_dists(Zx_tr), pairwise_sq_dists(Zx_te, Zx_tr), bwm, True); lxr_p, Pxr_p = eigh_psd(Kx_rn)
                else:
                    Zy_tr, Zy_te = (row_unit_l2(Zy_tr0), row_unit_l2(Zy_te0)) if unit_l2 else (Zy_tr0, Zy_te0)
                    lxl_p, Pxl_p, Kx_ltn_p = lxl, Pxl, Kx_ltn
                    lxr_p, Pxr_p, Kx_rtn_p = lxr, Pxr, Kx_rtn
                Ky_ln, Ky_ltn = center_kernel(Zy_tr @ Zy_tr.T, Zy_te @ Zy_tr.T, True); lyl_p, Pyl_p = eigh_psd(Ky_ln)
                al, bt, _ = fit_dual_rcca(lxl_p, Pxl_p, lyl_p, Pyl_p, blm, 1)
                rl.append(pearson_1d((Kx_ltn_p @ al)[:, 0], (Ky_ltn @ bt)[:, 0]))
                Ky_rn, Ky_rtn = build_rbf_kernel(pairwise_sq_dists(Zy_tr), pairwise_sq_dists(Zy_te, Zy_tr), bwm, True); lyr_p, Pyr_p = eigh_psd(Ky_rn)
                ar, br, _ = fit_dual_rcca(lxr_p, Pxr_p, lyr_p, Pyr_p, rlm, 1)
                rr.append(pearson_1d((Kx_rtn_p @ ar)[:, 0], (Ky_rtn @ br)[:, 0]))
            null_l[pi], null_r[pi] = np.mean(rl), np.mean(rr)
        res = {
            "roi": roi, "state": state_name, "unit_l2": unit_l2, "bws": str(bws),
            "linear_r1": obs_lin, "rbf_r1": obs_rbf, "delta": obs_delta,
            "rbf_p": float((np.sum(null_r >= obs_rbf) + 1.0) / (n_perm + 1.0)),
            "delta_p": float((np.sum((null_r - null_l) >= obs_delta) + 1.0) / (n_perm + 1.0)),
            "perm_status": f"ran_{n_perm}_perms",
        }
    save_json(res, c_json)
    return res


def knn_within_test_folds(X_raw, Y_raw, k_pls, ks=(3, 5, 10, 20), n_perm=1000, seed=42):
    folds = kfold_indices(X_raw.shape[0], cfg.N_OUTER, True, seed)
    rdm1_f, rdm2_f = [], []
    for tr, te in folds:
        Zx_tr, Zx_te, _ = preprocess_center_only(X_raw[tr], X_raw[te])
        Zy_tr, Zy_te, _ = preprocess_center_only(Y_raw[tr], Y_raw[te])
        _, Zx_te_d, _, Zy_te_d = _deflate_pls_primal(Zx_tr, Zx_te, Zy_tr, Zy_te, k_pls, unit_l2=False)
        rdm1_f.append(compute_corr_rdm(Zx_te_d)); rdm2_f.append(compute_corr_rdm(Zy_te_d))
    rng = np.random.default_rng(seed)
    out = []
    for k in ks:
        obs_l, null_m = [], np.zeros((5, n_perm))
        for fi in range(5):
            nf = rdm1_f[fi].shape[0]
            d1, d2 = rdm1_f[fi].copy(), rdm2_f[fi].copy()
            np.fill_diagonal(d1, np.inf); np.fill_diagonal(d2, np.inf)
            o1, o2 = np.argsort(d1, 1)[:, :k], np.argsort(d2, 1)[:, :k]
            M1, M2 = np.zeros((nf, nf)), np.zeros((nf, nf))
            M1[np.arange(nf)[:, None], o1] = 1.0; M2[np.arange(nf)[:, None], o2] = 1.0
            obs_l.append(float(np.sum(M1 * M2) / (nf * k)))
            for pi in range(n_perm):
                p = rng.permutation(nf)
                null_m[fi, pi] = float(np.sum(M1 * M2[np.ix_(p, p)]) / (nf * k))
        obs, null = float(np.mean(obs_l)), null_m.mean(0)
        out.append({
            "k": k, "observed_overlap": obs, "null_mean": float(null.mean()),
            "enrichment_ratio": float(obs / max(float(null.mean()), 1e-12)),
            "p_one_sided": float((np.sum(null >= obs) + 1.0) / (n_perm + 1.0)),
        })
    qs = bh_fdr(np.array([r["p_one_sided"] for r in out]))
    for r, q in zip(out, qs): r["fdr_q"] = float(q)
    return out


# ------------------------------------------------------------------------------
# Step 3 工具: 向量化快速聚类双门槛 & 非高斯性体检
# ------------------------------------------------------------------------------
def adjusted_rand_index(l1, l2):
    _, a = np.unique(l1, return_inverse=True); _, b = np.unique(l2, return_inverse=True)
    k1, k2, n = int(a.max()) + 1, int(b.max()) + 1, len(l1)
    if k1 < 2 and k2 < 2: return 1.0 if np.array_equal(a, b) else 0.0
    cont = np.bincount(a * k2 + b, minlength=k1 * k2).reshape(k1, k2).astype(np.float64)
    cs = np.sum(cont * (cont - 1.0) / 2.0)
    as_ = np.sum(cont.sum(1) * (cont.sum(1) - 1.0) / 2.0)
    bs_ = np.sum(cont.sum(0) * (cont.sum(0) - 1.0) / 2.0)
    exp = (as_ * bs_) / max(n * (n - 1.0) / 2.0, 1e-12)
    den = 0.5 * (as_ + bs_) - exp
    return float((cs - exp) / den) if abs(den) >= 1e-12 else 0.0

def silhouette_from_D(D, labels):
    _, inv = np.unique(labels, return_inverse=True)
    k = int(inv.max()) + 1
    if k < 2: return 0.0
    n = len(inv); counts = np.bincount(inv, minlength=k).astype(np.float64)
    oh = np.zeros((n, k)); oh[np.arange(n), inv] = 1.0
    sd = D @ oh; oc = counts[inv]; osum = sd[np.arange(n), inv]
    ac = np.divide(osum, oc - 1.0, out=np.zeros(n), where=oc > 1.0)
    mc = sd / np.maximum(counts[None, :], 1.0); mc[np.arange(n), inv] = np.inf
    bc = np.min(mc, axis=1); den = np.maximum(ac, bc)
    sil = np.divide(bc - ac, den, out=np.zeros(n), where=den > 1e-12)
    sil[oc <= 1.0] = 0.0
    return float(sil.mean())

def kmeans_pp(X, k, n_init=12, seed=42):
    rng = np.random.default_rng(seed); n, d = X.shape; bi, bl = np.inf, np.zeros(n, dtype=int)
    for _ in range(n_init):
        ct = np.empty((k, d)); ct[0] = X[rng.integers(n)]; d2 = np.sum((X - ct[0]) ** 2, axis=1)
        for ci in range(1, k):
            s = float(d2.sum())
            ct[ci] = X[rng.integers(n)] if s <= 1e-12 else X[int(rng.choice(n, p=d2 / s))]
            d2 = np.minimum(d2, np.sum((X - ct[ci]) ** 2, axis=1))
        lbl = np.full(n, -1, dtype=int)
        for _ in range(80):
            nl = np.argmin(pairwise_sq_dists(X, ct), axis=1)
            if np.array_equal(nl, lbl): break
            lbl = nl
            for ci in range(k):
                m = lbl == ci; ct[ci] = X[m].mean(0) if np.any(m) else X[rng.integers(n)]
        iner = float(np.sum((X - ct[lbl]) ** 2))
        if iner < bi: bi, bl = iner, lbl.copy()
    return bl

def ward_all_k_fast(X, k_list):
    n = X.shape[0]; ward = 0.5 * pairwise_sq_dists(X); np.fill_diagonal(ward, np.inf)
    active, sizes = np.ones(n, dtype=bool), np.ones(n)
    rm_col = np.argmin(ward, axis=1); rm_val = ward[np.arange(n), rm_col].copy(); merges = []
    for _ in range(n - 1):
        i = int(np.argmin(rm_val)); j = int(rm_col[i])
        if i > j: i, j = j, i
        merges.append((i, j))
        ni, nj = sizes[i], sizes[j]; act = active.copy(); act[i] = act[j] = False; nk = sizes[act]
        dn = ((ni + nk) * ward[i, act] + (nj + nk) * ward[j, act] - nk * ward[i, j]) / (ni + nj + nk)
        ward[i, act] = ward[act, i] = dn; ward[i, i] = np.inf; ward[j, :] = ward[:, j] = np.inf
        sizes[i] = ni + nj; active[j] = False; rm_val[j] = np.inf
        nr = active & ((rm_col == i) | (rm_col == j)); nr[i] = True
        for r in np.flatnonzero(nr):
            c = int(np.argmin(ward[r])); rm_col[r] = c; rm_val[r] = ward[r, c]
        bet = active & (~nr) & (ward[i, :] < rm_val)
        if np.any(bet): rm_val[bet] = ward[i, bet]; rm_col[bet] = i
    res, par, ck, ks = {}, np.arange(n), n, set(k_list)
    for a, b in merges:
        par[par == b] = a; ck -= 1
        if ck in ks: res[ck] = np.unique(par, return_inverse=True)[1]
    return res

def hopkins_stat(X, seed=42):
    n, d = X.shape; m = max(10, int(round(0.1 * n))); mins, maxs = X.min(0), X.max(0); rng = np.random.default_rng(seed); vals = []
    for _ in range(20):
        idx = rng.choice(n, size=m, replace=False); U = rng.uniform(mins, maxs, size=(m, d))
        du = np.sqrt(np.min(pairwise_sq_dists(U, X), axis=1))
        d2w = pairwise_sq_dists(X[idx], X); d2w[np.arange(m), idx] = np.inf; dw = np.sqrt(np.min(d2w, axis=1))
        med = max(float(np.median(np.concatenate([du, dw]))), 1e-12)
        us, ws = np.sum((du / med) ** min(d, 20)), np.sum((dw / med) ** min(d, 20))
        vals.append(float(us / max(us + ws, 1e-30)))
    return float(np.mean(vals))

def eval_clustering_and_nongauss(roi, sp_name, cs1, cs2, cm):
    c_json = cfg.CACHE_S3_DIR / f"clust_{roi}_{sp_name}.json"
    if c_json.is_file():
        print(f"  ⏭️ [{roi.upper()} | {sp_name}] 检测到聚类缓存，跳过")
        with open(c_json, "r", encoding="utf-8") as f:
            return json.load(f)

    k_dim = cm.shape[1]
    z = lambda A: (A - A.mean(0, keepdims=True)) / np.maximum(A.std(0, keepdims=True), 1e-12)
    Xm, X1, X2 = z(cm), z(cs1), z(cs2)
    Dm = np.sqrt(pairwise_sq_dists(Xm))
    n, k_list = Xm.shape[0], list(range(2, 11))
    rng = np.random.default_rng(cfg.SEED)

    U, _, _ = np.linalg.svd(Xm - Xm.mean(0), full_matrices=False)
    Xw = U[:, :k_dim] * np.sqrt(float(n))
    obs_hop = hopkins_stat(Xm, cfg.SEED)
    obs_kurt = float(np.max(np.abs(np.mean(Xw ** 4, axis=0) - 3.0)))
    cov_m = np.atleast_2d(np.cov(Xm, rowvar=False))

    g_samples, n_hop, n_kurt = [], [], []
    for gi in range(N_GAUSS_SIM):
        Xg = z(rng.multivariate_normal(np.zeros(k_dim), cov_m, size=n))
        g_samples.append((Xg, np.sqrt(pairwise_sq_dists(Xg))))
        Ug, _, _ = np.linalg.svd(Xg - Xg.mean(0), full_matrices=False); Xgw = Ug[:, :k_dim] * np.sqrt(float(n))
        n_hop.append(hopkins_stat(Xg, 1000 + gi)); n_kurt.append(float(np.max(np.abs(np.mean(Xgw ** 4, axis=0) - 3.0))))

    ng = {
        "roi": roi, "space": sp_name, "k_dim": k_dim,
        "hopkins_obs": obs_hop, "hopkins_p_gauss": float((np.sum(np.array(n_hop) >= obs_hop) + 1.0) / (N_GAUSS_SIM + 1.0)),
        "max_abs_kurt": obs_kurt, "kurt_p_gauss": float((np.sum(np.array(n_kurt) >= obs_kurt) + 1.0) / (N_GAUSS_SIM + 1.0)),
    }

    wm, w1, w2 = ward_all_k_fast(Xm, k_list), ward_all_k_fast(X1, k_list), ward_all_k_fast(X2, k_list)
    g_wards = [ward_all_k_fast(Xg, k_list) for Xg, _ in g_samples]
    rows = []
    for algo in ("KMeans", "Agglomerative_Ward"):
        aris, sils, l1d, l2d = {}, {}, {}, {}
        for k in k_list:
            lm = kmeans_pp(Xm, k, 12, 242 + k) if algo == "KMeans" else wm[k]
            sils[k] = silhouette_from_D(Dm, lm)
            l1d[k] = kmeans_pp(X1, k, 12, 42 + k) if algo == "KMeans" else w1[k]
            l2d[k] = kmeans_pp(X2, k, 12, 142 + k) if algo == "KMeans" else w2[k]
            aris[k] = adjusted_rand_index(l1d[k], l2d[k])
        k_star = max(k_list, key=lambda kk: aris[kk])
        obs_ari, obs_sil = aris[k_star], sils[k_star]
        null_ari = np.array([max(adjusted_rand_index(l1d[k], l2d[k][rng.permutation(n)]) for k in k_list) for _ in range(N_PERM_ARI)])
        p_ari = float((np.sum(null_ari >= obs_ari) + 1.0) / (N_PERM_ARI + 1.0))

        ns_k, ns_m = np.empty(N_GAUSS_SIM), np.empty(N_GAUSS_SIM)
        for gi, (Xg, Dg) in enumerate(g_samples):
            sg = [silhouette_from_D(Dg, kmeans_pp(Xg, k, 5, gi * 20 + k) if algo == "KMeans" else g_wards[gi][k]) for k in k_list]
            ns_k[gi] = sg[k_list.index(k_star)]; ns_m[gi] = max(sg)
        p_sk = float((np.sum(ns_k >= obs_sil) + 1.0) / (N_GAUSS_SIM + 1.0))
        p_sm = float((np.sum(ns_m >= obs_sil) + 1.0) / (N_GAUSS_SIM + 1.0))
        verdict = "discrete_clusters_confirmed" if (p_ari < 0.05 and p_sk < 0.05 and p_sm < 0.05) else ("continuous_gradient_not_discrete" if p_ari < 0.05 else "no_replicable_clusters")
        rows.append({
            "roi": roi, "space": sp_name, "algorithm": algo, "k_star": int(k_star),
            "obs_ari": float(obs_ari), "p_ari": p_ari, "obs_sil_kstar": float(obs_sil),
            "p_sil_kstar_gauss": p_sk, "p_sil_max_gauss": p_sm, "verdict": verdict,
        })
    out = {"rows": rows, "nongauss": ng}
    save_json(out, c_json)
    return out


def main() -> None:
    t0 = time.perf_counter()
    fmri = np.load(cfg.FMRI_CE_PATH, allow_pickle=True)
    sem = np.load(cfg.SEM_P0_PATH, allow_pickle=True)
    concepts = fmri["concepts"]
    c53 = sem["category53_binary"].astype(np.float64)
    mask592 = c53.sum(axis=1) > 0

    res_store, raw_store, core_store = {}, {}, {}
    for roi in cfg.ROIS:
        res_store[roi], raw_store[roi], core_store[roi] = {}, {}, {}
        for sub in cfg.SUBJECTS:
            for sp in cfg.SPLITS:
                key = f"{sub}_{sp}"
                y = fmri[f"{sub}_{roi}_{sp}"].astype(np.float64)
                p1 = np.load(cfg.CACHE_P1_DIR / f"p1_{roi}_{sub}_{sp}.npz")
                raw_store[roi][key] = y - y.mean(0, keepdims=True)
                res_store[roi][key] = p1["oos_residual"].astype(np.float64)
                core_store[roi][key] = p1["voxel_oos_r2"].astype(np.float64) > 0.0

    # 1. 全 15 对全局 RDM & 跨图主配对 k-NN
    print("=== [1/4] 全 15 对全局 RDM (720/592/128) 与局部 k-NN ===")
    rdm_rows, knn_rows = [], []
    all_pair_specs = (
        [("within_sub_cross_ex", ka, kb) for ka, kb in cfg.WITHIN_SUB_PAIRS]
        + [("cross_sub_within_ex", ka, kb) for ka, kb in cfg.WITHIN_EX_PAIRS]
        + [("cross_sub_cross_ex", ka, kb) for ka, kb in cfg.CROSS_EX_PAIRS]
    )
    for roi in cfg.ROIS:
        rdm_raw = {k: compute_corr_rdm(raw_store[roi][k]) for k in raw_store[roi]}
        rdm_res720 = {k: compute_corr_rdm(res_store[roi][k]) for k in res_store[roi]}
        rdm_res592 = {k: compute_corr_rdm(res_store[roi][k][mask592]) for k in res_store[roi]}
        rdm_res128 = {k: compute_corr_rdm(res_store[roi][k][~mask592]) for k in res_store[roi]}

        for cond, ka, kb in all_pair_specs:
            pname = f"{ka}_vs_{kb}"
            mtr = mantel_test(rdm_raw[ka], rdm_raw[kb], 500, cfg.SEED)
            mt7 = mantel_test(rdm_res720[ka], rdm_res720[kb], 1000, cfg.SEED)
            mt5 = mantel_test(rdm_res592[ka], rdm_res592[kb], 1000, cfg.SEED + 1)
            mt1 = mantel_test(rdm_res128[ka], rdm_res128[kb], 1000, cfg.SEED + 2)
            rdm_rows.append({
                "roi": roi, "condition": cond, "pair": pname,
                "raw_rdm_r": round(mtr["r"], 4),
                "res_r_720": round(mt7["r"], 4), "res_z_720": round(mt7["z"], 2), "res_p_720": round(mt7["p"], 4),
                "res_r_592": round(mt5["r"], 4), "res_p_592": round(mt5["p"], 4),
                "res_r_128": round(mt1["r"], 4), "res_p_128": round(mt1["p"], 4),
            })

        # 在主要跨图配对上算 k-NN & 导出命中概念对
        for ka, kb in [("sub01_A", "sub02_B"), ("sub01_B", "sub02_A")]:
            for kr in knn_overlap_test(rdm_res720[ka], rdm_res720[kb], ks=(5, 10, 20, 50), n_perm=1000, seed=cfg.SEED):
                knn_rows.append({"roi": roi, "state": "cross_ex_raw_residual", "pair": f"{ka}_vs_{kb}", **kr})
        extract_knn5_pairs(res_store[roi]["sub01_A"], res_store[roi]["sub02_B"], concepts).to_csv(
            cfg.RES_S3_DIR / f"{roi}_cross_ex_sub01A_sub02B_knn5_pairs.csv", index=False, encoding=cfg.CSV_ENCODING
        )

    pd.DataFrame(rdm_rows).to_csv(cfg.RES_S3_DIR / "stage3_15pairs_global_rdm.csv", index=False, encoding=cfg.CSV_ENCODING)

    # 2. 全部 6 组跨图 + 关键对照组 CV-PLS 独立置换检验 & 6 组内部对齐
    print("\n=== [2/4] 全部 6 组跨被试+跨图片配对 CV-PLS 独立置换检验 (300 perms) ===")
    pls_rows, cross_pair_match_rows = [], []
    pls_summary_by_roi = {}

    for roi in cfg.ROIS:
        pls_tests = (
            [("cross_ex", f"{ka}_vs_{kb}", ka, kb, res_store[roi][ka], res_store[roi][kb]) for ka, kb in cfg.CROSS_EX_PAIRS]
            + [("cross_ex_core_r2gt0", "sub01_A_vs_sub02_B_core", "sub01_A", "sub02_B", res_store[roi]["sub01_A"][:, core_store[roi]["sub01_A"]], res_store[roi]["sub02_B"][:, core_store[roi]["sub02_B"]])]
            + [("within_ex_ctrl", "sub01_A_vs_sub02_A", "sub01_A", "sub02_A", res_store[roi]["sub01_A"], res_store[roi]["sub02_A"])]
            + [("within_sub_ctrl", "sub01_A_vs_sub01_B", "sub01_A", "sub01_B", res_store[roi]["sub01_A"], res_store[roi]["sub01_B"])]
        )

        cross_coords_dict = {}
        cross_k_sigs = []
        for cond, tag, ka, kb, Xm, Ym in pls_tests:
            meta, coords = run_cv_pls_cached(roi, f"{cond}__{tag}", Xm, Ym)
            for d in range(N_DIMS_PLS):
                pls_rows.append({
                    "roi": roi, "condition": cond, "pair": tag, "dim": d + 1,
                    "mean_oos_r": round(meta["obs_r"][d], 4), "null_95": round(meta["null_95"][d], 4),
                    "p_one_sided": round(meta["p_vals"][d], 4), "fdr_q": round(meta["fdr_q"][d], 4),
                    "k_sig": meta["k_sig"],
                })
            if cond == "cross_ex":
                cross_coords_dict[tag] = coords
                cross_k_sigs.append(meta["k_sig"])
                print(f"  [{roi.upper()} | {tag:18s}] K_sig={meta['k_sig']}, OOS r[:3]={[round(x,4) for x in meta['obs_r'][:3]]}, q[:3]={[round(x,4) for x in meta['fdr_q'][:3]]}")
            else:
                print(f"  [{roi.upper()} | {cond:19s}] K_sig={meta['k_sig']}, OOS r[:3]={[round(x,4) for x in meta['obs_r'][:3]]}")

        # 仅在 6 组跨图配对内部对齐坐标（绝对不参照旧12图！）
        k_common = max(1, min(cross_k_sigs))
        ref_tag = f"{cfg.CROSS_EX_PAIRS[0][0]}_vs_{cfg.CROSS_EX_PAIRS[0][1]}"
        ref_sh = cross_coords_dict[ref_tag]["shared"][:, :k_common].astype(np.float64)
        aligned_cross = {ref_tag: {k: cross_coords_dict[ref_tag][k][:, :k_common].astype(np.float64) for k in ("shared", "oof_s1", "oof_s2")}}

        for ka, kb in cfg.CROSS_EX_PAIRS[1:]:
            t_tag = f"{ka}_vs_{kb}"
            cur = cross_coords_dict[t_tag]
            cur_sh = cur["shared"][:, :k_common].astype(np.float64)
            cur_s1 = cur["oof_s1"][:, :k_common].astype(np.float64)
            cur_s2 = cur["oof_s2"][:, :k_common].astype(np.float64)
            if k_common == 1:
                sgn = 1.0 if pearson_1d(cur_sh[:, 0], ref_sh[:, 0]) >= 0 else -1.0
                al_sh, al_s1, al_s2 = cur_sh * sgn, cur_s1 * sgn, cur_s2 * sgn
            else:
                U, _, Vt = np.linalg.svd(cur_sh.T @ ref_sh, full_matrices=False)
                R = U @ Vt
                al_sh, al_s1, al_s2 = cur_sh @ R, cur_s1 @ R, cur_s2 @ R
            aligned_cross[t_tag] = {"shared": al_sh, "oof_s1": al_s1, "oof_s2": al_s2}
            for d in range(k_common):
                cross_pair_match_rows.append({
                    "roi": roi, "ref_pair": ref_tag, "cmp_pair": t_tag, "axis": d + 1,
                    "r_cross_pair": round(pearson_1d(ref_sh[:, d], al_sh[:, d]), 4),
                    "r_592": round(pearson_1d(al_s1[mask592, d], al_s2[mask592, d]), 4),
                    "r_128": round(pearson_1d(al_s1[~mask592, d], al_s2[~mask592, d]), 4),
                })

        # 计算 6 组跨图共识轴坐标并存档
        cons_mat = np.mean([aligned_cross[f"{ka}_vs_{kb}"]["shared"] for ka, kb in cfg.CROSS_EX_PAIRS], axis=0)
        cons_mat = (cons_mat - cons_mat.mean(0, keepdims=True)) / np.maximum(cons_mat.std(0, keepdims=True), 1e-12)
        np.savez_compressed(
            cfg.CACHE_S3_DIR / f"{roi}_cross_exemplar_pls_coords.npz",
            concepts=concepts,
            k_sig_common=np.int32(k_common),
            consensus_shared=cons_mat.astype(np.float32),
            **{f"{t}_shared": aligned_cross[t]["shared"].astype(np.float32) for t in aligned_cross},
            **{f"{t}_s1": aligned_cross[t]["oof_s1"].astype(np.float32) for t in aligned_cross},
            **{f"{t}_s2": aligned_cross[t]["oof_s2"].astype(np.float32) for t in aligned_cross},
        )
        pls_summary_by_roi[roi] = k_common

    pd.DataFrame(pls_rows).to_csv(cfg.RES_S3_DIR / "stage3_cv_pls_results.csv", index=False, encoding=cfg.CSV_ENCODING)
    pd.DataFrame(cross_pair_match_rows).to_csv(cfg.RES_S3_DIR / "stage3_cross_pair_consistency.csv", index=False, encoding=cfg.CSV_ENCODING)

    # 3. 跨图主配对非线性流形检验 (含 Unit-L2 消融) + 扣除线性轴后 k-NN
    print("\n=== [3/4] 跨图主配对 (sub01_A vs sub02_B) 非线性流形与 Unit-L2 消融 ===")
    nonlin_rows = []
    for roi in cfg.ROIS:
        Xa, Yb = res_store[roi]["sub01_A"], res_store[roi]["sub02_B"]
        kc = pls_summary_by_roi[roi]
        for st_n, kp, ul2 in [
            ("phase1_residual", 0, False),
            ("linear_deflated", kc, False),
            ("phase1_residual_unit_l2", 0, True),
            ("linear_deflated_unit_l2", kc, True),
        ]:
            nonlin_rows.append(run_manifold_check_cached(roi, st_n, Xa, Yb, kp, ul2))
        for kr in knn_within_test_folds(Xa, Yb, kc, ks=(3, 5, 10, 20), n_perm=1000, seed=cfg.SEED):
            knn_rows.append({"roi": roi, "state": "cross_ex_linear_deflated", "pair": "sub01_A_vs_sub02_B", **kr})

    pd.DataFrame(nonlin_rows).to_csv(cfg.RES_S3_DIR / "stage3_nonlinear_unitl2_check.csv", index=False, encoding=cfg.CSV_ENCODING)
    pd.DataFrame(knn_rows).to_csv(cfg.RES_S3_DIR / "stage3_knn_raw_and_deflated.csv", index=False, encoding=cfg.CSV_ENCODING)

    # 4. 离散聚类双门槛与非高斯体检
    print("\n=== [4/4] 跨图显著 PLS 空间双门槛离散聚类与非高斯体检 ===")
    clust_rows, ng_rows = [], []
    for roi in cfg.ROIS:
        p3 = np.load(cfg.CACHE_S3_DIR / f"{roi}_cross_exemplar_pls_coords.npz")
        kc = int(p3["k_sig_common"])
        for t in ("sub01_A_vs_sub02_B", "sub01_B_vs_sub02_A"):
            out = eval_clustering_and_nongauss(roi, f"CrossEx_PLS_K{kc}_{t}", p3[f"{t}_s1"].astype(np.float64), p3[f"{t}_s2"].astype(np.float64), p3[f"{t}_shared"].astype(np.float64))
            clust_rows.extend(out["rows"]); ng_rows.append(out["nongauss"])
            for r in out["rows"]:
                print(f"  [{roi.upper()} | {t} | {r['algorithm']}] k*={r['k_star']}, ARI={r['obs_ari']:.4f}(p={r['p_ari']:.4f}), Sil_p_k*={r['p_sil_kstar_gauss']:.4f} -> {r['verdict']}")
            print(f"    NonGauss: Hopkins={out['nongauss']['hopkins_obs']:.3f}(p={out['nongauss']['hopkins_p_gauss']:.3f}), Max|Kurt|={out['nongauss']['max_abs_kurt']:.2f}(p={out['nongauss']['kurt_p_gauss']:.3f})")

    pd.DataFrame(clust_rows).to_csv(cfg.RES_S3_DIR / "stage3_clustering_test.csv", index=False, encoding=cfg.CSV_ENCODING)
    pd.DataFrame(ng_rows).to_csv(cfg.RES_S3_DIR / "stage3_nongaussianity_test.csv", index=False, encoding=cfg.CSV_ENCODING)

    # 5. 绘图 (3 张图)
    df_rdm = pd.read_csv(cfg.RES_S3_DIR / "stage3_15pairs_global_rdm.csv")
    df_pls = pd.read_csv(cfg.RES_S3_DIR / "stage3_cv_pls_results.csv")
    df_nl = pd.read_csv(cfg.RES_S3_DIR / "stage3_nonlinear_unitl2_check.csv")
    df_kn = pd.read_csv(cfg.RES_S3_DIR / "stage3_knn_raw_and_deflated.csv")

    # Fig 3.1: RDM 三条件对比 + 6 组跨图配对 Dim1-5 OOS r
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
    conds = ["within_sub_cross_ex", "cross_sub_within_ex", "cross_sub_cross_ex"]
    x = np.arange(3)
    axes[0].bar(x - 0.18, [df_rdm[(df_rdm["roi"]=="loc")&(df_rdm["condition"]==c)]["res_r_720"].mean() for c in conds], width=0.34, label="LOC", color="#1f77b4")
    axes[0].bar(x + 0.18, [df_rdm[(df_rdm["roi"]=="vvc")&(df_rdm["condition"]==c)]["res_r_720"].mean() for c in conds], width=0.34, label="VVC", color="#ff7f0e")
    axes[0].set_xticks(x); axes[0].set_xticklabels(["Within-Sub\nCross-Photo", "Cross-Sub\nSame-Photo", "Cross-Sub\nCross-Photo"])
    axes[0].set_ylabel("Mean Residual RDM r"); axes[0].set_title("Global RDM Survival"); axes[0].legend(frameon=False)

    for roi, col, mk in [("loc", "#1f77b4", "o"), ("vvc", "#ff7f0e", "s")]:
        sub_p = df_pls[(df_pls["roi"]==roi)&(df_pls["condition"]=="cross_ex")&(df_pls["dim"]<=6)]
        means = sub_p.groupby("dim")["mean_oos_r"].mean()
        sds = sub_p.groupby("dim")["mean_oos_r"].std()
        axes[1].errorbar(means.index, means.values, yerr=sds.values, marker=mk, label=f"{roi.upper()} Cross-Ex (6 pairs)", color=col, capsize=3)
    axes[1].axhline(0, color="gray", ls=":"); axes[1].set_xlabel("CV-PLS Dimension"); axes[1].set_ylabel("Mean OOS r")
    axes[1].set_title("Cross-Exemplar CV-PLS Scree (6 Pairs Mean ± SD)"); axes[1].legend(frameon=False)
    plt.tight_layout(); fig.savefig(FIG_DIR / "fig3_1_cross_exemplar_rdm_and_pls.png"); plt.close(fig)

    # Fig 3.2: k-NN 与 Nonlinear Unit-L2
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160)
    for roi, col in [("loc", "#1f77b4"), ("vvc", "#ff7f0e")]:
        kr_raw = df_kn[(df_kn["roi"]==roi)&(df_kn["state"]=="cross_ex_raw_residual")&(df_kn["pair"]=="sub01_A_vs_sub02_B")]
        kr_def = df_kn[(df_kn["roi"]==roi)&(df_kn["state"]=="cross_ex_linear_deflated")]
        axes[0].plot(kr_raw["k"], kr_raw["enrichment_ratio"], "o-", color=col, label=f"{roi.upper()} Raw Res")
        axes[0].plot(kr_def["k"], kr_def["enrichment_ratio"], "^--", color=col, alpha=0.65, label=f"{roi.upper()} PLS-Deflated")
    axes[0].axhline(1.0, color="gray", ls=":"); axes[0].set_title("Cross-Exemplar Local k-NN Overlap"); axes[0].set_xlabel("k"); axes[0].set_ylabel("Enrichment Ratio"); axes[0].legend(frameon=False, fontsize=8)

    sub_loc_nl = df_nl[df_nl["roi"]=="loc"]
    xp = np.arange(len(sub_loc_nl))
    axes[1].bar(xp - 0.16, sub_loc_nl["linear_r1"], width=0.3, label="Linear CV-rCCA", color="#1f77b4")
    axes[1].bar(xp + 0.16, sub_loc_nl["rbf_r1"], width=0.3, label="RBF CV-KCCA", color="#ff7f0e")
    axes[1].set_xticks(xp); axes[1].set_xticklabels(["P1 Res", "PLS-Def", "P1 Unit-L2", "PLS-Def\nUnit-L2"], fontsize=8.5)
    axes[1].set_ylabel("Dim-1 OOS r"); axes[1].set_title("LOC Cross-Exemplar Nonlinear & Unit-L2 Check"); axes[1].legend(frameon=False, fontsize=8)
    plt.tight_layout(); fig.savefig(FIG_DIR / "fig3_2_nonlinear_unitl2_and_knn.png"); plt.close(fig)

    print(f"\n✅ Stage 3 全套独立分析完成! 总耗时 {time.perf_counter()-t0:.1f}s，产物已保存至 {cfg.RES_S3_DIR}")

if __name__ == "__main__":
    main()
