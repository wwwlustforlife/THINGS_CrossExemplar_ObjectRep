# -*- coding: utf-8 -*-
"""
05_phase2_purity_audit.py — 跨照片 Set A / Set B 残差完备性与非线性边界审计 (全 12 组全跑)
检查项:
  1. 反向多元线性解码 (raw vs phase1_residual -> THINGS-53 / DINOv2_split / V1_self / V1_opp_same & cross split Top-10 PCs)
  2. 跨被试去均值 V1 RDM 对称检验 (覆盖同图与跨图 V1 对照)
  3. 非线性 RBF 核 Ridge 审计 (3-block 乘积核 & 纯 DINOv2 核，全 2 ROIs × 3 被试 × 2 半集，逐组断点缓存)
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
sys.path.insert(0, str(ROOT / "scripts"))

import project_config as cfg
from core_utils import (
    bh_fdr,
    center_kernel,
    compute_corr_rdm,
    kfold_indices,
    mantel_test,
    pairwise_sq_dists,
    pearson_1d,
    roc_auc_binary,
    save_json,
)

N_PCS = 10
C53_COMMON_MIN_POS = 15
RBF_BWS = (0.25, 0.5, 1.0, 2.0, 4.0)
ALPHAS = cfg.ALPHAS_P1
ALPHA_BATCH = 5
N_PERM = 1000
ZERO_EPS = 1e-12


def build_linear_z_kernel(x_tr: np.ndarray, x_ev: np.ndarray, scale_mode: str = "zscore"):
    stds = x_tr.std(axis=0)
    keep = stds >= ZERO_EPS
    if not np.any(keep):
        return np.zeros((x_tr.shape[0], x_tr.shape[0])), np.zeros((x_ev.shape[0], x_tr.shape[0]))
    xt, xe = x_tr[:, keep], x_ev[:, keep]
    mu = xt.mean(axis=0, keepdims=True)
    zt, ze = xt - mu, xe - mu
    if scale_mode == "zscore":
        sd = stds[keep][None, :]
        zt, ze = zt / sd, ze / sd
    ktr, kev = zt @ zt.T, ze @ zt.T
    ts = float(np.trace(ktr) / x_tr.shape[0])
    return (ktr / ts, kev / ts) if ts >= 1e-12 else (np.zeros_like(ktr), np.zeros_like(kev))


def fit_top_k_pca_train_only(x_tr: np.ndarray, x_te: np.ndarray, n_pcs: int):
    stds = x_tr.std(axis=0)
    keep = stds >= ZERO_EPS
    xt, xe = x_tr[:, keep], x_te[:, keep]
    mu, sd = xt.mean(axis=0, keepdims=True), stds[keep][None, :]
    zt, ze = (xt - mu) / sd, (xe - mu) / sd
    _, _, vt = np.linalg.svd(zt, full_matrices=False)
    v_top = vt[:n_pcs].T
    return zt @ v_top, ze @ v_top


def dual_single_kernel_nested_cv(x_input, y_fixed, folds, per_fold_pca_source=None, n_pcs=N_PCS):
    n_samples = x_input.shape[0]
    n_targets = n_pcs if per_fold_pca_source is not None else y_fixed.shape[1]
    oos_pred = np.zeros((n_samples, n_targets), dtype=np.float64) if y_fixed is not None else None
    oos_pred_no_int = np.zeros((n_samples, n_targets), dtype=np.float64) if y_fixed is not None else None
    fold_r2 = np.empty((len(folds), n_targets), dtype=np.float64)

    for f_no, (tr_idx, te_idx) in enumerate(folds, start=1):
        x_tr_o, x_te_o = x_input[tr_idx], x_input[te_idx]
        if per_fold_pca_source is not None:
            y_tr_o, y_te_o = fit_top_k_pca_train_only(per_fold_pca_source[tr_idx], per_fold_pca_source[te_idx], n_pcs)
        else:
            y_tr_o, y_te_o = y_fixed[tr_idx], y_fixed[te_idx]

        in_folds = kfold_indices(len(tr_idx), n_splits=cfg.N_INNER, shuffle=True, seed=cfg.SEED + f_no)
        sse = np.zeros((len(ALPHAS), n_targets), dtype=np.float64)
        for itr, iva in in_folds:
            k_tr_i, k_va_i = build_linear_z_kernel(x_tr_o[itr], x_tr_o[iva], "zscore")
            ym = y_tr_o[itr].mean(0, keepdims=True)
            yt, yv = y_tr_o[itr] - ym, y_tr_o[iva] - ym
            evals, q = np.linalg.eigh(k_tr_i)
            evals = np.maximum(evals, 0.0)
            u, b = q.T @ yt, k_va_i @ q
            for ai, al in enumerate(ALPHAS):
                sse[ai] += np.sum((b @ (u / (evals[:, None] + float(al))) - yv) ** 2, axis=0)

        best_a = np.argmin(sse, axis=0)
        k_tr, k_te = build_linear_z_kernel(x_tr_o, x_te_o, "zscore")
        ym_o = y_tr_o.mean(0, keepdims=True)
        yt_o = y_tr_o - ym_o
        evals, q = np.linalg.eigh(k_tr)
        evals = np.maximum(evals, 0.0)
        b_te = k_te @ q

        pred_te = np.empty_like(y_te_o)
        pred_ce = np.empty_like(y_te_o)
        for ai in np.unique(best_a):
            m = best_a == ai
            delta = b_te @ ((q.T @ yt_o[:, m]) / (evals[:, None] + float(ALPHAS[ai])))
            pred_ce[:, m] = delta
            pred_te[:, m] = ym_o[:, m] + delta

        if oos_pred is not None:
            oos_pred[te_idx] = pred_te
            oos_pred_no_int[te_idx] = pred_ce

        ss_res = np.sum((y_te_o - pred_te) ** 2, axis=0)
        ss_tot = np.sum((y_te_o - y_te_o.mean(0, keepdims=True)) ** 2, axis=0)
        fold_r2[f_no - 1] = 1.0 - ss_res / (ss_tot + 1e-12)

    return {"oos_pred": oos_pred, "oos_pred_no_int": oos_pred_no_int, "mean_r2_per_target": fold_r2.mean(axis=0)}


def mean_fold_auc_subset(y_true_mat, y_score_mat, col_mask, folds):
    cat_means = []
    for c in np.flatnonzero(col_mask):
        f_aucs = []
        for _, te_idx in folds:
            yt_f = y_true_mat[te_idx, c]
            n_pos = int(np.sum(yt_f > 0.5))
            if 0 < n_pos < len(te_idx):
                f_aucs.append(roc_auc_binary(yt_f, y_score_mat[te_idx, c]))
        if f_aucs:
            cat_means.append(float(np.mean(f_aucs)))
    return float(np.mean(cat_means)) if cat_means else float("nan")


def compute_oos_metrics(y_true, y_pred):
    res = y_true - y_pred
    cen = y_true - y_true.mean(0, keepdims=True)
    ss_res, ss_tot = np.sum(res ** 2, axis=0), np.sum(cen ** 2, axis=0)
    r2_v = 1.0 - ss_res / (ss_tot + 1e-12)
    return {
        "mean_voxel_oos_r2": float(r2_v.mean()),
        "median_voxel_oos_r2": float(np.median(r2_v)),
        "global_oos_r2": float(1.0 - ss_res.sum() / (ss_tot.sum() + 1e-12)),
        "frac_vox_r2_gt_002": float(np.mean(r2_v > 0.02)),
    }


def build_rbf_scaled_features(blocks_tr, blocks_ev, scale_modes):
    z_tr_parts, z_ev_parts = [], []
    n_tr = blocks_tr[0].shape[0]
    for x_tr, x_ev, mode in zip(blocks_tr, blocks_ev, scale_modes):
        sd = x_tr.std(axis=0)
        keep = sd >= ZERO_EPS
        if not np.any(keep): continue
        xt, xe = x_tr[:, keep], x_ev[:, keep]
        mu = xt.mean(0, keepdims=True)
        zt, ze = xt - mu, xe - mu
        if mode == "zscore":
            zt, ze = zt / sd[keep][None, :], ze / sd[keep][None, :]
        ts = float(np.sum(zt * zt) / n_tr)
        if ts >= 1e-12:
            inv_s = 1.0 / np.sqrt(ts)
            z_tr_parts.append(zt * inv_s); z_ev_parts.append(ze * inv_s)
    return np.hstack(z_tr_parts), np.hstack(z_ev_parts)


def run_rbf_audit_cached(roi, sub, sp, audit_name, blocks_all, scale_modes, y_res, folds):
    c_npz = cfg.CACHE_P2_DIR / f"rbf_{roi}_{sub}_{sp}_{audit_name}.npz"
    c_json = cfg.CACHE_P2_DIR / f"rbf_{roi}_{sub}_{sp}_{audit_name}.json"
    if c_npz.is_file() and c_json.is_file():
        print(f"  ⏭️ [{roi.upper()} | {sub}_{sp} | {audit_name}] 检测到缓存，跳过")
        with open(c_json, "r", encoding="utf-8") as f:
            return np.load(c_npz)["rbf_oos_pred"].astype(np.float64), json.load(f)

    n_samples, n_vox = y_res.shape
    n_bw, n_al = len(RBF_BWS), len(ALPHAS)
    rbf_pred = np.zeros_like(y_res)
    best_a_folds = np.empty((cfg.N_OUTER, n_vox))

    t0 = time.perf_counter()
    for f_no, (tr_idx, te_idx) in enumerate(folds, start=1):
        b_tr_o, b_te_o = [b[tr_idx] for b in blocks_all], [b[te_idx] for b in blocks_all]
        y_tr_o = y_res[tr_idx]
        in_folds = kfold_indices(len(tr_idx), n_splits=cfg.N_INNER, shuffle=True, seed=cfg.SEED + f_no)
        tot_sse = np.zeros((n_bw, n_al, n_vox), dtype=np.float64)

        for itr, iva in in_folds:
            zt, zv = build_rbf_scaled_features([b[itr] for b in b_tr_o], [b[iva] for b in b_tr_o], scale_modes)
            d2_tr, d2_va = pairwise_sq_dists(zt), pairwise_sq_dists(zv, zt)
            med_d2 = max(float(np.median(d2_tr[np.triu_indices(len(itr), k=1)])), 1e-12)
            ym = y_tr_o[itr].mean(0, keepdims=True)
            yt, yv = y_tr_o[itr] - ym, y_tr_o[iva] - ym
            n_va = len(iva)
            for bi, mult in enumerate(RBF_BWS):
                g_rbf = 1.0 / (2.0 * (mult ** 2) * med_d2)
                ktr, kva = center_kernel(np.exp(-g_rbf * d2_tr), np.exp(-g_rbf * d2_va), trace_norm=True)
                evals, q = np.linalg.eigh(ktr)
                evals = np.maximum(evals, 0.0)
                u, b = q.T @ yt, kva @ q
                for st in range(0, n_al, ALPHA_BATCH):
                    ed = min(st + ALPHA_BATCH, n_al)
                    inv_e = 1.0 / (evals[None, :] + ALPHAS[st:ed, None])
                    b_sc = (b[None, :, :] * inv_e[:, None, :]).reshape((ed - st) * n_va, -1)
                    pred_v = (b_sc @ u).reshape(ed - st, n_va, n_vox)
                    tot_sse[bi, st:ed, :] += np.sum((pred_v - yv[None, :, :]) ** 2, axis=1)

        flat_best = np.argmin(tot_sse.reshape(n_bw * n_al, n_vox), axis=0)
        bbw, bal = flat_best // n_al, flat_best % n_al

        zt_o, ze_o = build_rbf_scaled_features(b_tr_o, b_te_o, scale_modes)
        d2_tr_o, d2_te_o = pairwise_sq_dists(zt_o), pairwise_sq_dists(ze_o, zt_o)
        med_d2_o = max(float(np.median(d2_tr_o[np.triu_indices(len(tr_idx), k=1)])), 1e-12)
        ym_o = y_tr_o.mean(0, keepdims=True)
        yt_o = y_tr_o - ym_o

        for bi in np.unique(bbw):
            g_rbf = 1.0 / (2.0 * (RBF_BWS[bi] ** 2) * med_d2_o)
            ktr, kte = center_kernel(np.exp(-g_rbf * d2_tr_o), np.exp(-g_rbf * d2_te_o), trace_norm=True)
            evals, q = np.linalg.eigh(ktr)
            evals = np.maximum(evals, 0.0)
            bte = kte @ q
            for ai in np.unique(bal[bbw == bi]):
                vm = (bbw == bi) & (bal == ai)
                rbf_pred[np.ix_(te_idx, np.flatnonzero(vm))] = ym_o[:, vm] + bte @ ((q.T @ yt_o[:, vm]) / (evals[:, None] + float(ALPHAS[ai])))
        best_a_folds[f_no - 1] = ALPHAS[bal]

    metrics = compute_oos_metrics(y_res, rbf_pred)
    metrics["alpha_median"] = float(np.median(best_a_folds))
    metrics["frac_alpha_at_max"] = float(np.mean(np.isclose(best_a_folds, ALPHAS[-1])))
    np.savez_compressed(c_npz, rbf_oos_pred=rbf_pred.astype(np.float32))
    save_json(metrics, c_json)
    print(f"  💾 [{roi.upper()} | {sub}_{sp} | {audit_name}] ({time.perf_counter()-t0:.1f}s) | extra global R2={metrics['global_oos_r2']:.5f}")
    return rbf_pred, metrics


def main() -> None:
    t_start = time.perf_counter()
    fmri = np.load(cfg.FMRI_CE_PATH, allow_pickle=True)
    feat = np.load(cfg.FEAT_CE_PATH, allow_pickle=True)
    sem = np.load(cfg.SEM_P0_PATH, allow_pickle=True)

    concepts = fmri["concepts"]
    c53 = sem["category53_binary"].astype(np.float64)
    common_mask = c53.sum(axis=0) >= C53_COMMON_MIN_POS
    labeled_592 = c53.sum(axis=1) > 0
    folds = kfold_indices(len(concepts), n_splits=cfg.N_OUTER, shuffle=True, seed=cfg.SEED)

    dino_by_sp = {
        sp: np.hstack([feat[f"{k}_{sp}"].astype(np.float64) for k in ("dinov2_block8_cls", "dinov2_last_cls", "dinov2_last_patch_mean")])
        for sp in cfg.SPLITS
    }

    for roi in cfg.ROIS:
        print(f"\n{'='*75}\n开始 Cross-Exemplar Phase 2 完整完备性审计: {roi.upper()} (全 3 被试 × 2 半集)\n{'='*75}")
        raw_map, res_map, r2_map, v1_map = {}, {}, {}, {}
        for sub in cfg.SUBJECTS:
            for sp in cfg.SPLITS:
                key = f"{sub}_{sp}"
                raw_map[key] = fmri[f"{sub}_{roi}_{sp}"].astype(np.float64)
                v1_map[key] = fmri[f"{sub}_evc_{sp}"].astype(np.float64)
                p1_npz = np.load(cfg.CACHE_P1_DIR / f"p1_{roi}_{sub}_{sp}.npz")
                res_map[key] = p1_npz["oos_residual"].astype(np.float64)
                r2_map[key] = p1_npz["voxel_oos_r2"].astype(np.float64)

        # [1/3] 反向线性解码 (支持缓存跳过)
        p_c53_csv = cfg.RES_P2_DIR / f"{roi}_phase2_reverse_decoding_c53.csv"
        p_pc_csv = cfg.RES_P2_DIR / f"{roi}_phase2_reverse_decoding_pcs.csv"
        if p_c53_csv.is_file() and p_pc_csv.is_file():
            print("  ⏭️ [1/3] 反向解码 CSV 已存在，直接读取")
            df_c53, df_pc = pd.read_csv(p_c53_csv), pd.read_csv(p_pc_csv)
        else:
            c53_rows, pc_rows = [], []
            for sub in cfg.SUBJECTS:
                opp_subs = [s for s in cfg.SUBJECTS if s != sub]
                for sp in cfg.SPLITS:
                    other_sp = "B" if sp == "A" else "A"
                    key = f"{sub}_{sp}"
                    for st_name, x_br in [(f"raw_{roi}", raw_map[key]), (f"phase1_residual_{roi}", res_map[key])]:
                        out_c = dual_single_kernel_nested_cv(x_br, c53, folds)
                        sc = out_c["oos_pred"]
                        aucs = np.array([roc_auc_binary(c53[:, c], sc[:, c]) for c in range(53)])
                        m_c = compute_oos_metrics(c53, sc)
                        c53_rows.append({
                            "roi": roi, "subject": sub, "split": sp, "input_state": st_name,
                            "n_cats_auc_gt_055": int(np.sum(aucs > 0.55)),
                            "mean_fold_auc_common": mean_fold_auc_subset(c53, sc, common_mask, folds),
                            "global_oos_r2": m_c["global_oos_r2"],
                        })

                        pc_targets = [(f"dinov2_{sp}_top10_pcs", dino_by_sp[sp]), (f"v1_self_{sp}_top10_pcs", v1_map[key])]
                        for opp in opp_subs:
                            pc_targets.append((f"v1_opp_{opp}_{sp}_same_split", v1_map[f"{opp}_{sp}"]))
                            pc_targets.append((f"v1_opp_{opp}_{other_sp}_cross_split", v1_map[f"{opp}_{other_sp}"]))
                        for t_lbl, src in pc_targets:
                            r2s = dual_single_kernel_nested_cv(x_br, None, folds, per_fold_pca_source=src)["mean_r2_per_target"]
                            pc_rows.append({
                                "roi": roi, "subject": sub, "split": sp, "input_state": st_name,
                                "target": t_lbl, "pc1_r2": float(r2s[0]), "mean_top10_r2": float(r2s.mean()), "max_top10_r2": float(r2s.max()),
                            })
            df_c53, df_pc = pd.DataFrame(c53_rows), pd.DataFrame(pc_rows)
            df_c53.to_csv(p_c53_csv, index=False, encoding=cfg.CSV_ENCODING)
            df_pc.to_csv(p_pc_csv, index=False, encoding=cfg.CSV_ENCODING)

        # [2/3] 跨被试 V1 RDM 检查
        p_v1_csv = cfg.RES_P2_DIR / f"{roi}_phase2_cross_subject_v1_rdm.csv"
        if p_v1_csv.is_file():
            df_v1 = pd.read_csv(p_v1_csv)
        else:
            rdm_v1 = {k: compute_corr_rdm(v1_map[k]) for k in v1_map}
            rdm_res = {k: compute_corr_rdm(res_map[k]) for k in res_map}
            v1_rows = []
            for ka in res_map:
                sa, spa = ka.split("_")
                for kb in v1_map:
                    sb, spb = kb.split("_")
                    if sa == sb: continue
                    mt = mantel_test(rdm_res[ka], rdm_v1[kb], n_perm=N_PERM, seed=cfg.SEED)
                    v1_rows.append({"roi": roi, "res_key": ka, "v1_key": kb, "is_cross_split": (spa != spb), **mt})
            df_v1 = pd.DataFrame(v1_rows)
            df_v1.to_csv(p_v1_csv, index=False, encoding=cfg.CSV_ENCODING)

        # [3/3] 全 12 组非线性 RBF 审计
        print(f"--- [{roi.upper()} 3/3] 全 6 组 Set A/B 非线性 RBF 审计 ---")
        rbf_vox_rows, rbf_pair_rows = [], []
        for audit_name, blk_fn, s_modes in [
            ("rbf_3block_product", lambda s, sp: [v1_map[f"{s}_{sp}"], dino_by_sp[sp], c53], ("zscore", "zscore", "center_only")),
            ("rbf_dinov2_only",    lambda s, sp: [dino_by_sp[sp]], ("zscore",)),
        ]:
            post_res_map = {}
            for sub in cfg.SUBJECTS:
                for sp in cfg.SPLITS:
                    key = f"{sub}_{sp}"
                    pred_s, m_s = run_rbf_audit_cached(roi, sub, sp, audit_name, blk_fn(sub, sp), s_modes, res_map[key], folds)
                    post_res_map[key] = res_map[key] - pred_s
                    rbf_vox_rows.append({"roi": roi, "audit_model": audit_name, "subject": sub, "split": sp, **m_s})

            # 检查剥离 RBF 后在全部跨图 6 组 + 同图 6 组配对上的 RDM 留存
            for cond, pairs_l in [("cross_exemplar", cfg.CROSS_EX_PAIRS), ("within_exemplar", cfg.WITHIN_EX_PAIRS)]:
                for pi, (ka, kb) in enumerate(pairs_l):
                    mt_all = mantel_test(compute_corr_rdm(post_res_map[ka]), compute_corr_rdm(post_res_map[kb]), n_perm=N_PERM, seed=cfg.SEED + pi)
                    mt_592 = mantel_test(compute_corr_rdm(post_res_map[ka][labeled_592]), compute_corr_rdm(post_res_map[kb][labeled_592]), n_perm=N_PERM, seed=cfg.SEED + pi + 10)
                    rbf_pair_rows.append({
                        "roi": roi, "audit_model": audit_name, "condition": cond, "pair": f"{ka}_vs_{kb}",
                        "post_rbf_r_720": mt_all["r"], "p_720": mt_all["p"], "post_rbf_r_592": mt_592["r"], "p_592": mt_592["p"],
                    })

        df_rv = pd.DataFrame(rbf_vox_rows)
        df_rp = pd.DataFrame(rbf_pair_rows)
        df_rv.to_csv(cfg.RES_P2_DIR / f"{roi}_phase2_rbf_voxel_metrics.csv", index=False, encoding=cfg.CSV_ENCODING)
        df_rp.to_csv(cfg.RES_P2_DIR / f"{roi}_phase2_rbf_pair_rdm.csv", index=False, encoding=cfg.CSV_ENCODING)

        res_c = df_c53[df_c53["input_state"].str.startswith("phase1_residual")]
        res_p = df_pc[df_pc["input_state"].str.startswith("phase1_residual")]
        print(f"\n🎯 [{roi.upper()}] Phase 2 审计硬门槛汇总:")
        print(f"  - THINGS-53 残差解码: max AUC>0.55 类数 = {res_c['n_cats_auc_gt_055'].max()}/53, max global R2 = {res_c['global_oos_r2'].max():.5f}")
        print(f"  - DINOv2 / V1 Top-10 PCs 残差解码: max mean_top10_r2 = {res_p['mean_top10_r2'].max():.5f}")
        print(f"  - 24 条跨被试 V1 RDM: max r = {df_v1['r'].max():.5f}, min p = {df_v1['p'].min():.4f}")
        print(f"  - 非线性 RBF 额外方差: max global R2 = {df_rv['global_oos_r2'].max():.5f}, max frac>0.02 = {df_rv['frac_vox_r2_gt_002'].max():.5f}")

    print(f"\n✅ 全套 12 组 Phase 2 审计完成! 总耗时 {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
