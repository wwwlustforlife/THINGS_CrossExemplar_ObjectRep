# -*- coding: utf-8 -*-
"""
07_phase4_attribution.py — 跨照片独立显著轴的精简分层归因与 6/6 极端概念词筛选
内容：
  1. 精简竞争模型编码 R2 & 两步正交增量 (ResNet50_L1L2, L3L4, CLIP_Image, Vis_All, RBF_Vis_Joint, CLIP_Text, SBERT, THINGS66)
  2. 独立 Cross-Exemplar PLS 轴预测 66 个 THINGS-66 命名维度 (Raw vs Post_ResNet50_L3L4 vs Post_CLIP_Image vs Post_Vis_All)
  3. 剥离全视觉与语义后，全脑区跨图 RDM (6跨图 + 6同图) 留存与第 3 被试跨图预测留存
  4. 独立筛选 Raw 6/6 全中 & (Raw 6/6 ∩ Post-Vis 6/6) 双重保留极端词 (若某端 < 4 个则自动补充 >=5/6 in Top-25)
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path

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
    kfold_indices,
    mantel_test,
    pairwise_sq_dists,
    pearson_1d,
    save_json,
)

FIG_DIR = cfg.RES_P4_DIR / "figures"
CACHE_P4_DIR = cfg.ASSETS_DIR / "cache_phase4"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_P4_DIR.mkdir(parents=True, exist_ok=True)

ALPHAS = cfg.ALPHAS_P4
RBF_BWS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
TOP_K_EXTREME = 25


def zscore_cols(X: np.ndarray) -> np.ndarray:
    m = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-12)
    return (X - m) / sd


def _build_block_kernels(blocks, idx_tr, idx_ev):
    kt_s = np.zeros((len(idx_tr), len(idx_tr)))
    ke_s = np.zeros((len(idx_ev), len(idx_tr)))
    for Xb, mode in blocks:
        xt, xe = Xb[idx_tr], Xb[idx_ev]
        sd = xt.std(0, ddof=0)
        v = sd >= 1e-12
        if not np.any(v): continue
        xt, xe = xt[:, v], xe[:, v]
        mu = xt.mean(0, keepdims=True)
        zt, ze = xt - mu, xe - mu
        if mode == "zscore":
            zt, ze = zt / sd[v][None, :], ze / sd[v][None, :]
        kt, ke = center_kernel(zt @ zt.T, ze @ zt.T, trace_norm=True)
        kt_s += kt; ke_s += ke
    nb = float(len(blocks))
    return kt_s / nb, ke_s / nb


def nested_kernel_ridge_oof(blocks, Y, seed=cfg.SEED):
    n, q = Y.shape
    folds = kfold_indices(n, cfg.N_OUTER, True, seed)
    oof_p, oof_b = np.zeros_like(Y, dtype=np.float64), np.zeros_like(Y, dtype=np.float64)
    for f_i, (tr, te) in enumerate(folds):
        in_f = kfold_indices(len(tr), cfg.N_INNER, True, seed + f_i + 1)
        mse = np.zeros((len(ALPHAS), q), dtype=np.float64)
        for itr, iva in in_f:
            Ki, Kiv = _build_block_kernels(blocks, tr[itr], tr[iva])
            lam, P = eigh_psd(Ki)
            ym = Y[tr[itr]].mean(0, keepdims=True)
            Uv, Pr = Kiv @ P, P.T @ (Y[tr[itr]] - ym)
            yv = Y[tr[iva]] - ym
            for ai, al in enumerate(ALPHAS):
                mse[ai] += np.sum((yv - Uv @ ((1.0 / (lam + al))[:, None] * Pr)) ** 2, axis=0)
        ba = np.argmin(mse, axis=0)
        Kt, Kte = _build_block_kernels(blocks, tr, te)
        lamo, Po = eigh_psd(Kt)
        ymo = Y[tr].mean(0, keepdims=True)
        Ute, Pro = Kte @ Po, Po.T @ (Y[tr] - ymo)
        for ai in np.unique(ba):
            m = ba == ai
            oof_p[np.ix_(te, np.flatnonzero(m))] = ymo[:, m] + Ute @ ((1.0 / (lamo + ALPHAS[ai]))[:, None] * Pro[:, m])
        oof_b[te] = ymo
    sst = np.sum((Y - oof_b) ** 2, axis=0)
    sse = np.sum((Y - oof_p) ** 2, axis=0)
    return {
        "oof_pred": oof_p, "oof_res": Y - oof_p,
        "col_r2": 1.0 - sse / np.maximum(sst, 1e-12),
        "global_r2": float(1.0 - sse.sum() / max(float(sst.sum()), 1e-12)),
    }


def nested_rbf_joint_oof(blocks, Y, seed=cfg.SEED):
    n, q = Y.shape
    folds = kfold_indices(n, cfg.N_OUTER, True, seed)
    oof_p, oof_b = np.zeros_like(Y, dtype=np.float64), np.zeros_like(Y, dtype=np.float64)
    def _cat(itr, iev):
        tp, ep = [], []
        for Xb, mode in blocks:
            xt, xe = Xb[itr], Xb[iev]
            sd = xt.std(0, ddof=0); v = sd >= 1e-12
            if not np.any(v): continue
            xt, xe = xt[:, v], xe[:, v]; mu = xt.mean(0, keepdims=True)
            zt, ze = xt - mu, xe - mu
            if mode == "zscore": zt, ze = zt / sd[v][None, :], ze / sd[v][None, :]
            ts = float(np.sum(zt * zt) / len(itr))
            if ts >= 1e-12: tp.append(zt / np.sqrt(ts)); ep.append(ze / np.sqrt(ts))
        return np.hstack(tp), np.hstack(ep)
    for fi, (tr, te) in enumerate(folds):
        in_f = kfold_indices(len(tr), cfg.N_INNER, True, seed + fi + 1)
        mse = np.zeros((len(RBF_BWS), len(ALPHAS), q))
        for itr, iva in in_f:
            Zt, Zv = _cat(tr[itr], tr[iva]); D2t, D2v = pairwise_sq_dists(Zt), pairwise_sq_dists(Zv, Zt)
            ym = Y[tr[itr]].mean(0, keepdims=True); yc_t, yc_v = Y[tr[itr]] - ym, Y[tr[iva]] - ym
            for bi, bw in enumerate(RBF_BWS):
                Ki, Kiv = build_rbf_kernel(D2t, D2v, bw, True); lam, P = eigh_psd(Ki)
                Uv, Pr = Kiv @ P, P.T @ yc_t
                for ai, al in enumerate(ALPHAS):
                    mse[bi, ai] += np.sum((yc_v - Uv @ ((1.0 / (lam + al))[:, None] * Pr)) ** 2, axis=0)
        fb = np.argmin(mse.reshape(len(RBF_BWS) * len(ALPHAS), q), axis=0)
        bbw, bal = fb // len(ALPHAS), fb % len(ALPHAS)
        Zto, Zeo = _cat(tr, te); D2to, D2eo = pairwise_sq_dists(Zto), pairwise_sq_dists(Zeo, Zto)
        ymo = Y[tr].mean(0, keepdims=True); yco = Y[tr] - ymo
        for bi in np.unique(bbw):
            Kt, Kte = build_rbf_kernel(D2to, D2eo, RBF_BWS[bi], True); lamo, Po = eigh_psd(Kt)
            Ute, Pro = Kte @ Po, Po.T @ yco
            for ai in np.unique(bal[bbw == bi]):
                m = (bbw == bi) & (bal == ai)
                oof_p[np.ix_(te, np.flatnonzero(m))] = ymo[:, m] + Ute @ ((1.0 / (lamo + ALPHAS[ai]))[:, None] * Pro[:, m])
        oof_b[te] = ymo
    sst = np.sum((Y - oof_b) ** 2, axis=0); sse = np.sum((Y - oof_p) ** 2, axis=0)
    return {"oof_res": Y - oof_p, "global_r2": float(1.0 - sse.sum() / max(float(sst.sum()), 1e-12))}


def perm_corr_1d(a, b, n_perm=1000, seed=cfg.SEED):
    obs = pearson_1d(a, b)
    rng = np.random.default_rng(seed)
    n = len(a)
    cnt = sum(pearson_1d(a, b[rng.permutation(n)]) >= obs for _ in range(n_perm))
    return obs, float((cnt + 1.0) / (n_perm + 1.0))


def eval_axes_predict_t66(X_axes, Y_66, labels_66, roi, space_tag, state_tag):
    n, m = Y_66.shape
    folds = kfold_indices(n, cfg.N_OUTER, True, cfg.SEED)
    oof_p, oof_b = np.zeros_like(Y_66), np.zeros_like(Y_66)
    for tr, te in folds:
        mx, sdx = X_axes[tr].mean(0, keepdims=True), np.maximum(X_axes[tr].std(0, keepdims=True), 1e-12)
        Ztr, Zte = (X_axes[tr] - mx) / sdx, (X_axes[te] - mx) / sdx
        ym = Y_66[tr].mean(0, keepdims=True)
        W = np.linalg.lstsq(Ztr, Y_66[tr] - ym, rcond=1e-10)[0]
        oof_p[te] = Zte @ W + ym; oof_b[te] = ym
    r2 = 1.0 - np.sum((Y_66 - oof_p) ** 2, 0) / np.maximum(np.sum((Y_66 - oof_b) ** 2, 0), 1e-12)
    Yn = Y_66 - Y_66.mean(0, keepdims=True); Yn /= np.maximum(np.linalg.norm(Yn, axis=0, keepdims=True), 1e-12)
    Ph = oof_p - oof_p.mean(0, keepdims=True); Ph /= np.maximum(np.linalg.norm(Ph, axis=0, keepdims=True), 1e-12)
    obs_r = np.sum(Yn * Ph, axis=0)
    rng = np.random.default_rng(cfg.SEED)
    ge = np.zeros(m)
    for _ in range(1000): ge += (np.sum(Yn[rng.permutation(n)] * Ph, axis=0) >= obs_r)
    pv = (ge + 1.0) / 1001.0; qv = bh_fdr(pv)
    return pd.DataFrame({
        "roi": roi, "space": space_tag, "state": state_tag, "dim_idx": np.arange(1, m + 1), "label": labels_66,
        "oos_r2": r2, "oos_r": obs_r, "p_perm": pv, "fdr_q": qv,
    }).sort_values("oos_r2", ascending=False)


def main() -> None:
    t0 = time.perf_counter()

    # 1. 加载全部特征与脑数据
    feat_ce = np.load(cfg.FEAT_CE_PATH, allow_pickle=True)
    t66_npz = np.load(cfg.T66_SBERT_PATH, allow_pickle=True)
    clip_txt_npz = np.load(cfg.CLIP_TXT_PATH, allow_pickle=True)
    concepts = feat_ce["concepts"].astype(object)
    assert np.array_equal(t66_npz["concepts"], concepts) and np.array_equal(clip_txt_npz["concepts"], concepts)

    # 概念平均视觉特征 (用于拟合跨照片共享轴) 与 分半集特征 (用于体素级各自剥离)
    avg_f = lambda k: 0.5 * (feat_ce[f"{k}_A"].astype(np.float64) + feat_ce[f"{k}_B"].astype(np.float64))
    res_l1l2_avg = np.hstack([zscore_cols(avg_f("resnet50_layer1")), zscore_cols(avg_f("resnet50_layer2"))])
    res_l3l4_avg = np.hstack([zscore_cols(avg_f("resnet50_layer3")), zscore_cols(avg_f("resnet50_layer4"))])
    res_all4_avg = np.hstack([res_l1l2_avg, res_l3l4_avg])
    dino_avg = np.hstack([avg_f("dinov2_block8_cls"), avg_f("dinov2_last_cls"), avg_f("dinov2_last_patch_mean")])
    clip_img_avg = avg_f("clip_image_l14")

    res_l3l4_by_sp = {sp: np.hstack([zscore_cols(feat_ce[f"resnet50_layer3_{sp}"].astype(np.float64)), zscore_cols(feat_ce[f"resnet50_layer4_{sp}"].astype(np.float64))]) for sp in cfg.SPLITS}
    res_all4_by_sp = {sp: np.hstack([zscore_cols(feat_ce[f"resnet50_layer{i}_{sp}"].astype(np.float64)) for i in range(1, 5)]) for sp in cfg.SPLITS}
    clip_img_by_sp = {sp: feat_ce[f"clip_image_l14_{sp}"].astype(np.float64) for sp in cfg.SPLITS}

    clip_txt = clip_txt_npz["clip_text_l14"].astype(np.float64)
    X_t66 = t66_npz["things66"].astype(np.float64)
    labels_66 = [str(x) for x in t66_npz["labels66"]]
    X_sbert = t66_npz["sbert"].astype(np.float64)

    comp_models = {
        "ResNet50_L1L2": [(res_l1l2_avg, "zscore")],
        "ResNet50_L3L4": [(res_l3l4_avg, "zscore")],
        "CLIP_Image": [(clip_img_avg, "zscore")],
        "Vis_All": [(res_all4_avg, "zscore"), (clip_img_avg, "zscore")],
        "CLIP_Text": [(clip_txt, "zscore")],
        "SBERT": [(X_sbert, "zscore")],
        "THINGS66": [(X_t66, "center_only")],
    }

    # 2. 对 LOC & VVC 独立 Cross-Exemplar PLS 轴跑精简归因 + 两步增量 + THINGS-66 命名
    print("=== [1/4] 独立 Cross-Exemplar PLS 轴精简归因与两步增量 ===")
    enc_rows, incr_rows, named_dfs = [], [], []
    fit_cache = {}
    p3_coords_by_roi = {}

    for roi in cfg.ROIS:
        p3 = np.load(cfg.CACHE_S3_DIR / f"{roi}_cross_exemplar_pls_coords.npz", allow_pickle=True)
        p3_coords_by_roi[roi] = p3
        kc = int(p3["k_sig_common"])

        targets = [
            (f"{roi.upper()}_CrossEx_1A2B", p3["sub01_A_vs_sub02_B_shared"][:, :kc].astype(np.float64), p3["sub01_A_vs_sub02_B_s1"][:, :kc].astype(np.float64), p3["sub01_A_vs_sub02_B_s2"][:, :kc].astype(np.float64)),
            (f"{roi.upper()}_CrossEx_1B2A", p3["sub01_B_vs_sub02_A_shared"][:, :kc].astype(np.float64), p3["sub01_B_vs_sub02_A_s1"][:, :kc].astype(np.float64), p3["sub01_B_vs_sub02_A_s2"][:, :kc].astype(np.float64)),
            (f"{roi.upper()}_CrossEx_6PairConsensus", p3["consensus_shared"][:, :kc].astype(np.float64), None, None),
        ]

        for sp_tag, Ym, Ys1, Ys2 in targets:
            fit_cache[sp_tag] = {}
            if Ys1 is not None:
                rb, pb = perm_corr_1d(Ys1[:, 0], Ys2[:, 0], 1000, cfg.SEED)
            else:
                rb, pb = np.nan, np.nan
            enc_rows.append({"roi": roi, "space": sp_tag, "model": "Baseline_Phase1", "global_oos_r2": 0.0, "cross_sub_r_after": rb, "cross_sub_p_after": pb})

            for m_n, blks in comp_models.items():
                fm = nested_kernel_ridge_oof(blks, Ym)
                fit_cache[sp_tag][m_n] = fm
                if Ys1 is not None:
                    fs1 = nested_kernel_ridge_oof(blks, Ys1)
                    fs2 = nested_kernel_ridge_oof(blks, Ys2)
                    ra, pa = perm_corr_1d(fs1["oof_res"][:, 0], fs2["oof_res"][:, 0], 1000, cfg.SEED)
                else:
                    ra, pa = np.nan, np.nan
                enc_rows.append({"roi": roi, "space": sp_tag, "model": m_n, "global_oos_r2": fm["global_r2"], "cross_sub_r_after": ra, "cross_sub_p_after": pa})

            # 非线性视觉对照
            rbf_v = nested_rbf_joint_oof([(dino_avg, "zscore"), (res_l3l4_avg, "zscore"), (clip_img_avg, "zscore")], Ym)
            enc_rows.append({"roi": roi, "space": sp_tag, "model": "RBF_Vis_Joint", "global_oos_r2": rbf_v["global_r2"], "cross_sub_r_after": np.nan, "cross_sub_p_after": np.nan})

            # 两步正交增量 (无核稀释)
            for base_lbl, base_key, probes in [
                ("post_ResNet50_L3L4", "ResNet50_L3L4", ["CLIP_Image", "THINGS66", "SBERT", "CLIP_Text"]),
                ("post_CLIP_Text", "CLIP_Text", ["CLIP_Image", "THINGS66"]),
                ("post_CLIP_Image", "CLIP_Image", ["THINGS66", "SBERT"]),
                ("post_Vis_All", "Vis_All", ["THINGS66", "SBERT", "CLIP_Text"]),
            ]:
                Yr = fit_cache[sp_tag][base_key]["oof_res"]
                for prb in probes:
                    fi = nested_kernel_ridge_oof(comp_models[prb], Yr)
                    incr_rows.append({"roi": roi, "space": sp_tag, "controlling_base": base_lbl, "probe": prb, "incr_oos_r2": fi["global_r2"]})

            # THINGS-66 命名检验
            for st_lbl, Xax in [
                ("Raw", Ym),
                ("Post_ResNet50_L3L4", fit_cache[sp_tag]["ResNet50_L3L4"]["oof_res"]),
                ("Post_CLIP_Image", fit_cache[sp_tag]["CLIP_Image"]["oof_res"]),
                ("Post_Vis_All", fit_cache[sp_tag]["Vis_All"]["oof_res"]),
            ]:
                dfn = eval_axes_predict_t66(Xax, X_t66, labels_66, roi, sp_tag, st_lbl)
                named_dfs.append(dfn)

    df_enc = pd.DataFrame(enc_rows)
    df_incr = pd.DataFrame(incr_rows)
    df_named = pd.concat(named_dfs, ignore_index=True)
    df_enc.to_csv(cfg.RES_P4_DIR / "phase4_1_competing_models_r2.csv", index=False, encoding=cfg.CSV_ENCODING)
    df_incr.to_csv(cfg.RES_P4_DIR / "phase4_2_two_stage_increments.csv", index=False, encoding=cfg.CSV_ENCODING)
    df_named.to_csv(cfg.RES_P4_DIR / "phase4_3_named_things66_dims.csv", index=False, encoding=cfg.CSV_ENCODING)

    print("\n--- [摘要] 单模型对 6-Pair 共识轴的 Global OOS R2 ---")
    print(df_enc[df_enc["space"].str.contains("Consensus")][["roi", "model", "global_oos_r2"]].to_string(index=False))
    print("\n--- [摘要] 两步正交增量 (6-Pair 共识轴) ---")
    print(df_incr[df_incr["space"].str.contains("Consensus")].to_string(index=False))
    print("\n--- [摘要] THINGS-66 显著命中维数 (FDR<0.05) ---")
    print(df_named.groupby(["space", "state"], sort=False).agg(n_sig=("fdr_q", lambda s: int((s < 0.05).sum())), top1_label=("label", "first"), top1_r2=("oos_r2", "first"), top1_q=("fdr_q", "first")).reset_index().to_string(index=False))

    # 3. 全脑区体素级剥离后的 Cross-Exemplar RDM 留存 (6 跨图 + 6 同图)
    print("\n=== [2/4] 全脑区体素匹配剥离视觉/语义后的跨图 vs 同图 RDM 留存 ===")
    full_rdm_rows = []
    sem_models = {"THINGS66": [(X_t66, "center_only")], "SBERT": [(X_sbert, "zscore")]}
    vox_states = [
        ("Phase1_Baseline", lambda sp: None),
        ("After_ResNet50_L3L4", lambda sp: [(res_l3l4_by_sp[sp], "zscore")]),
        ("After_CLIP_Image", lambda sp: [(clip_img_by_sp[sp], "zscore")]),
        ("After_Vis_All", lambda sp: [(res_all4_by_sp[sp], "zscore"), (clip_img_by_sp[sp], "zscore")]),
        ("After_THINGS66", lambda sp: sem_models["THINGS66"]),
        ("After_SBERT", lambda sp: sem_models["SBERT"]),
        ("After_Full_Vis_plus_Sem", lambda sp: [(res_all4_by_sp[sp], "zscore"), (clip_img_by_sp[sp], "zscore"), (X_t66, "center_only"), (X_sbert, "zscore")]),
    ]

    for roi in cfg.ROIS:
        p1_res = {f"{sub}_{sp}": np.load(cfg.CACHE_P1_DIR / f"p1_{roi}_{sub}_{sp}.npz")["oos_residual"].astype(np.float64) for sub in cfg.SUBJECTS for sp in cfg.SPLITS}
        for st_lbl, blk_fn in vox_states:
            post_mats = {}
            for sub in cfg.SUBJECTS:
                for sp in cfg.SPLITS:
                    key = f"{sub}_{sp}"
                    blks = blk_fn(sp)
                    if blks is None:
                        post_mats[key] = p1_res[key]
                    else:
                        c_npz = CACHE_P4_DIR / f"vox_{roi}_{key}_{st_lbl}.npz"
                        if c_npz.is_file():
                            post_mats[key] = np.load(c_npz)["oof_res"].astype(np.float64)
                        else:
                            out_f = nested_kernel_ridge_oof(blks, p1_res[key])
                            post_mats[key] = out_f["oof_res"]
                            np.savez_compressed(c_npz, oof_res=out_f["oof_res"].astype(np.float32))
            rdms = {k: compute_corr_rdm(post_mats[k]) for k in post_mats}
            for cond, pairs_l in [("cross_sub_cross_ex", cfg.CROSS_EX_PAIRS), ("cross_sub_within_ex", cfg.WITHIN_EX_PAIRS)]:
                for ka, kb in pairs_l:
                    mt = mantel_test(rdms[ka], rdms[kb], 1000, cfg.SEED)
                    full_rdm_rows.append({"roi": roi, "state": st_lbl, "condition": cond, "pair": f"{ka}_vs_{kb}", "rdm_r": mt["r"], "z": mt["z"], "p": mt["p"]})

    df_frdm = pd.DataFrame(full_rdm_rows)
    df_frdm.to_csv(cfg.RES_P4_DIR / "phase4_4_full_roi_rdm_survival.csv", index=False, encoding=cfg.CSV_ENCODING)
    print(df_frdm.groupby(["roi", "state", "condition"], sort=False).agg(mean_r=("rdm_r", "mean"), n_sig=("p", lambda s: int((s < 0.05).sum()))).reset_index().to_string(index=False))

    # 4. 筛选 Raw 6/6 全中 & (Raw 6/6 ∩ Post-Vis 6/6) 双重保留极端词 (若 < 4 个补充 >=5/6)
    print("\n=== [3/4] 独立筛选跨 6 组合 Raw 6/6 与 Post-Vis (CLIP+ResNet) 6/6 双重保留极端词 ===")
    extreme_manifest = []
    extreme_detail_rows = []
    vis_all_blocks = [(res_all4_avg, "zscore"), (clip_img_avg, "zscore")]

    for roi in cfg.ROIS:
        p3 = p3_coords_by_roi[roi]
        pair_tags = [f"{ka}_vs_{kb}" for ka, kb in cfg.CROSS_EX_PAIRS]
        raw_pair_sc = {t: zscore_cols(p3[f"{t}_shared"][:, 0:1])[:, 0] for t in pair_tags}
        post_pair_sc = {t: zscore_cols(nested_kernel_ridge_oof(vis_all_blocks, raw_pair_sc[t][:, None])["oof_res"])[:, 0] for t in pair_tags}
        cons_raw = zscore_cols(p3["consensus_shared"][:, 0:1])[:, 0]
        cons_post = zscore_cols(nested_kernel_ridge_oof(vis_all_blocks, cons_raw[:, None])["oof_res"])[:, 0]

        for pole, sort_asc in [("Negative", True), ("Positive", False)]:
            raw_sets = {t: set((np.argsort(raw_pair_sc[t]) if sort_asc else np.argsort(raw_pair_sc[t])[::-1])[:TOP_K_EXTREME].tolist()) for t in pair_tags}
            post_sets = {t: set((np.argsort(post_pair_sc[t]) if sort_asc else np.argsort(post_pair_sc[t])[::-1])[:TOP_K_EXTREME].tolist()) for t in pair_tags}

            raw_6of6 = sorted([i for i in range(720) if sum(i in raw_sets[t] for t in pair_tags) == 6], key=lambda i: cons_raw[i], reverse=not sort_asc)
            raw_ge5 = sorted([i for i in range(720) if sum(i in raw_sets[t] for t in pair_tags) >= 5], key=lambda i: (sum(i in raw_sets[t] for t in pair_tags), -cons_raw[i] if sort_asc else cons_raw[i]), reverse=True)

            dual_6of6 = sorted([i for i in range(720) if (sum(i in raw_sets[t] for t in pair_tags) == 6 and sum(i in post_sets[t] for t in pair_tags) == 6)], key=lambda i: cons_post[i], reverse=not sort_asc)
            dual_ge5 = sorted([i for i in range(720) if (sum(i in raw_sets[t] for t in pair_tags) >= 5 and sum(i in post_sets[t] for t in pair_tags) >= 5)], key=lambda i: (sum(i in raw_sets[t] for t in pair_tags) + sum(i in post_sets[t] for t in pair_tags), -cons_post[i] if sort_asc else cons_post[i]), reverse=True)

            cons_raw_top10 = [str(concepts[i]) for i in (np.argsort(cons_raw) if sort_asc else np.argsort(cons_raw)[::-1])[:10]]
            cons_post_top10 = [str(concepts[i]) for i in (np.argsort(cons_post) if sort_asc else np.argsort(cons_post)[::-1])[:10]]

            print(f"\n>>> [{roi.upper()} Ax1 | {pole} 端]")
            print(f"  [Raw  6/6 全中 ({len(raw_6of6):2d}个)]: {', '.join(str(concepts[i]) for i in raw_6of6)}")
            if len(raw_6of6) < 4:
                print(f"  [补充 Raw >=5/6 ({len(raw_ge5):2d}个)]: {', '.join(f'{concepts[i]}({sum(i in raw_sets[t] for t in pair_tags)})' for i in raw_ge5)}")
            print(f"  [Dual 6/6 双全中 ({len(dual_6of6):2d}个)]: {', '.join(str(concepts[i]) for i in dual_6of6)}")
            if len(dual_6of6) < 4:
                print(f"  [补充 Dual >=5/6 ({len(dual_ge5):2d}个)]: {', '.join(f'{concepts[i]}({sum(i in raw_sets[t] for t in pair_tags)}+{sum(i in post_sets[t] for t in pair_tags)})' for i in dual_ge5)}")
            print(f"  [6对均值 Top10] Raw: {', '.join(cons_raw_top10[:8])} | Post-Vis: {', '.join(cons_post_top10[:8])}")

            extreme_manifest.append({
                "roi": roi, "pole": pole,
                "raw_6of6": [str(concepts[i]) for i in raw_6of6],
                "raw_ge5": [str(concepts[i]) for i in raw_ge5],
                "dual_6of6": [str(concepts[i]) for i in dual_6of6],
                "dual_ge5": [str(concepts[i]) for i in dual_ge5],
                "cons_raw_top10": cons_raw_top10,
                "cons_post_top10": cons_post_top10,
            })
            for st_c, idxs in [("raw_6of6", raw_6of6), ("raw_ge5", raw_ge5), ("dual_6of6", dual_6of6), ("dual_ge5", dual_ge5)]:
                for rk, idx in enumerate(idxs):
                    extreme_detail_rows.append({
                        "roi": roi, "pole": pole, "tier": st_c, "rank": rk + 1, "concept": str(concepts[idx]),
                        "raw_hits_of_6": int(sum(idx in raw_sets[t] for t in pair_tags)),
                        "post_vis_hits_of_6": int(sum(idx in post_sets[t] for t in pair_tags)),
                        "cons_raw_z": round(float(cons_raw[idx]), 3), "cons_post_vis_z": round(float(cons_post[idx]), 3),
                    })

    save_json(extreme_manifest, cfg.RES_P4_DIR / "extreme_words_for_montage.json")
    pd.DataFrame(extreme_detail_rows).to_csv(cfg.RES_P4_DIR / "phase4_5_extreme_words_cross6pairs.csv", index=False, encoding=cfg.CSV_ENCODING)

    # 5. 绘图 (2 张核心图)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
    m_plot = ["ResNet50_L1L2", "ResNet50_L3L4", "CLIP_Image", "Vis_All", "RBF_Vis_Joint", "CLIP_Text", "SBERT", "THINGS66"]
    lbl_plot = ["RN_L12", "RN_L34", "CLIP_Img", "Vis_All", "RBF_Vis", "CLIP_Txt", "SBERT", "T66"]
    xp = np.arange(len(m_plot))
    loc_v = [float(df_enc[(df_enc["space"]=="LOC_CrossEx_6PairConsensus")&(df_enc["model"]==m)]["global_oos_r2"].iloc[0]) for m in m_plot]
    vvc_v = [float(df_enc[(df_enc["space"]=="VVC_CrossEx_6PairConsensus")&(df_enc["model"]==m)]["global_oos_r2"].iloc[0]) for m in m_plot]
    axes[0].bar(xp - 0.18, loc_v, width=0.35, label="LOC CrossEx Ax1", color="#1f77b4")
    axes[0].bar(xp + 0.18, vvc_v, width=0.35, label="VVC CrossEx Ax1", color="#ff7f0e")
    axes[0].axhline(0, color="black", lw=0.8); axes[0].set_xticks(xp); axes[0].set_xticklabels(lbl_plot, rotation=25, fontsize=8)
    axes[0].set_ylabel("Global OOS R2"); axes[0].set_title("Cross-Exemplar Consensus Axis Encoding"); axes[0].legend(frameon=False, fontsize=8)

    fr_ce = df_frdm[df_frdm["condition"]=="cross_sub_cross_ex"].groupby(["roi", "state"], sort=False)["rdm_r"].mean().unstack(0)
    st_ord = [s for s, _ in vox_states]
    xr = np.arange(len(st_ord))
    axes[1].bar(xr - 0.18, [fr_ce.loc[s, "loc"] for s in st_ord], width=0.35, label="LOC Cross-Ex", color="#1f77b4")
    axes[1].bar(xr + 0.18, [fr_ce.loc[s, "vvc"] for s in st_ord], width=0.35, label="VVC Cross-Ex", color="#ff7f0e")
    axes[1].set_xticks(xr); axes[1].set_xticklabels(["Base", "RN34", "CLIP_I", "VisAll", "T66", "SBERT", "Full"], rotation=25, fontsize=8)
    axes[1].set_ylabel("Mean Cross-Exemplar RDM r"); axes[1].set_title("Full-ROI Cross-Exemplar RDM Survival"); axes[1].legend(frameon=False, fontsize=8)
    plt.tight_layout(); fig.savefig(FIG_DIR / "fig4_1_cross_exemplar_attribution.png"); plt.close(fig)

    print(f"\n✅ 精简 Phase 4 全部完成! 总耗时 {time.perf_counter()-t0:.1f}s，产物保存至 {cfg.RES_P4_DIR}")


if __name__ == "__main__":
    main()
