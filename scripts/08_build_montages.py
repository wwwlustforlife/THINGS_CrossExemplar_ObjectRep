# -*- coding: utf-8 -*-
"""
08_build_montages.py — 抽取 6 对跨图共识 Raw Top-10 与 Post-Vis 双重留存词原图
- 每张 Montage 展示 1 张典型代表图，呈“剥离前 10 词 -> 剥离后留存词”筛选对照
- 同时在本地打包保存每个概念的 Set A (1张) + Set B (1张) 独立原图对照
"""

from __future__ import annotations
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path_importer_cache.clear()
importlib.invalidate_caches()

import project_config as cfg
from core_utils import center_kernel, eigh_psd, kfold_indices, save_json

PHOTO_AB_DIR = cfg.MONTAGE_DIR / "individual_SetA_SetB_photos"
MON_OUT_DIR = cfg.MONTAGE_DIR / "montages"
TMP_IMG = Path("/tmp/ce_montage_imgs")
for d in [PHOTO_AB_DIR, MON_OUT_DIR, TMP_IMG]:
    d.mkdir(parents=True, exist_ok=True)


def zscore_cols(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(0, keepdims=True)) / np.maximum(X.std(0, keepdims=True), 1e-12)


def quick_vis_resid(vis_blocks, Y, seed=cfg.SEED):
    n, q = Y.shape
    folds = kfold_indices(n, cfg.N_OUTER, True, seed)
    oof = np.zeros_like(Y)
    ALPHAS = cfg.ALPHAS_P4
    def _bk(itr, iev):
        ks_t, ks_e = np.zeros((len(itr), len(itr))), np.zeros((len(iev), len(itr)))
        for Xb, m in vis_blocks:
            xt, xe = Xb[itr], Xb[iev]; sd = xt.std(0, ddof=0); v = sd >= 1e-12
            xt, xe = xt[:, v], xe[:, v]; mu = xt.mean(0, keepdims=True); zt, ze = xt - mu, xe - mu
            if m == "zscore": zt, ze = zt / sd[v][None, :], ze / sd[v][None, :]
            kt, ke = center_kernel(zt @ zt.T, ze @ zt.T, True); ks_t += kt; ks_e += ke
        return ks_t / len(vis_blocks), ks_e / len(vis_blocks)
    for fi, (tr, te) in enumerate(folds):
        inf = kfold_indices(len(tr), cfg.N_INNER, True, seed + fi + 1); mse = np.zeros((len(ALPHAS), q))
        for itr, iva in inf:
            Ki, Kiv = _bk(tr[itr], tr[iva]); lam, P = eigh_psd(Ki); ym = Y[tr[itr]].mean(0, keepdims=True)
            Uv, Pr = Kiv @ P, P.T @ (Y[tr[itr]] - ym); yv = Y[tr[iva]] - ym
            for ai, al in enumerate(ALPHAS): mse[ai] += np.sum((yv - Uv @ ((1.0 / (lam + al))[:, None] * Pr)) ** 2, 0)
        ba = np.argmin(mse, 0); Kt, Kte = _bk(tr, te); lamo, Po = eigh_psd(Kt); ymo = Y[tr].mean(0, keepdims=True)
        Ute, Pro = Kte @ Po, Po.T @ (Y[tr] - ymo)
        for ai in np.unique(ba): m = ba == ai; oof[np.ix_(te, np.flatnonzero(m))] = ymo[:, m] + Ute @ ((1.0 / (lamo + ALPHAS[ai]))[:, None] * Pro[:, m])
    return Y - oof


def main() -> None:
    feat_ce = np.load(cfg.FEAT_CE_PATH, allow_pickle=True)
    avg_f = lambda k: 0.5 * (feat_ce[f"{k}_A"].astype(np.float64) + feat_ce[f"{k}_B"].astype(np.float64))
    res_all4 = np.hstack([zscore_cols(avg_f(f"resnet50_layer{i}")) for i in range(1, 5)])
    vis_blocks = [(res_all4, "zscore"), (avg_f("clip_image_l14"), "zscore")]

    groups = []
    manifest_rows = []
    all_needed_words = set()

    for idx_r, roi in enumerate(cfg.ROIS):
        p3 = np.load(cfg.CACHE_S3_DIR / f"{roi}_cross_exemplar_pls_coords.npz", allow_pickle=True)
        concepts = p3["concepts"]
        c_raw = zscore_cols(p3["consensus_shared"][:, 0:1].astype(np.float64))[:, 0]
        c_post = zscore_cols(quick_vis_resid(vis_blocks, c_raw[:, None]))[:, 0]

        ord_r_neg, ord_r_pos = np.argsort(c_raw), np.argsort(c_raw)[::-1]
        ord_p_neg, ord_p_pos = np.argsort(c_post), np.argsort(c_post)[::-1]

        raw_neg10 = [str(concepts[i]) for i in ord_r_neg[:10]]
        raw_pos10 = [str(concepts[i]) for i in ord_r_pos[:10]]
        post_neg10_set = {str(concepts[i]) for i in ord_p_neg[:10]}
        post_pos10_set = {str(concepts[i]) for i in ord_p_pos[:10]}

        ret_neg = [w for w in raw_neg10 if w in post_neg10_set]
        ret_pos = [w for w in raw_pos10 if w in post_pos10_set]

        for w_l in (raw_neg10, raw_pos10):
            all_needed_words.update(w_l)

        groups.append({
            "id": f"{idx_r*2+1}_{roi.upper()}_CrossEx_Ax1_Raw_Top10",
            "title": f"{roi.upper()} Cross-Exemplar Axis 1 — Raw 6-Pair Consensus Top-10",
            "neg_label": "Negative Top-10", "neg_words": raw_neg10,
            "pos_label": "Positive Top-10", "pos_words": raw_pos10,
        })
        groups.append({
            "id": f"{idx_r*2+2}_{roi.upper()}_CrossEx_Ax1_PostVis_Retained",
            "title": f"{roi.upper()} Cross-Exemplar Axis 1 — Retained After CLIP+ResNet50 (Raw10 ∩ Post10)",
            "neg_label": f"Retained Neg ({len(ret_neg)}/10)", "neg_words": ret_neg,
            "pos_label": f"Retained Pos ({len(ret_pos)}/10)", "pos_words": ret_pos,
        })
        manifest_rows.append({
            "roi": roi, "raw_neg10": ", ".join(raw_neg10), "retained_neg": ", ".join(ret_neg),
            "raw_pos10": ", ".join(raw_pos10), "retained_pos": ", ".join(ret_pos),
        })

    pd.DataFrame(manifest_rows).to_csv(cfg.RES_P4_DIR / "phase4_6_montage_word_summary.csv", index=False, encoding=cfg.CSV_ENCODING)
    all_words = sorted(all_needed_words)
    print(f"🎯 共需提取 {len(all_words)} 个极端概念的 Set A & Set B 照片: {all_words}")

    # 读取 split_manifest 找每个概念 Set A 第一张 & Set B 第一张
    split_df = pd.read_csv(cfg.DATA_META_DIR / "cross_exemplar_split_manifest.csv")
    word_to_stims = {}
    for w in all_words:
        st_a = sorted(split_df[(split_df["concept"] == w) & (split_df["split"] == "A")]["stimulus"].tolist())[0]
        st_b = sorted(split_df[(split_df["concept"] == w) & (split_df["split"] == "B")]["stimulus"].tolist())[0]
        word_to_stims[w] = {"A": st_a, "B": st_b}

    # 从 OSF 临时拉取并只解压所需的照片
    img_root = TMP_IMG / "things_images"
    if not img_root.exists():
        zp = TMP_IMG / "images_THINGS.zip"
        if not zp.exists():
            print(">>> 正在临时下载 images_THINGS.zip (~5GB)...")
            subprocess.run(["osf", "-p", "jum2f", "fetch", "osfstorage/images_THINGS.zip", str(zp)], check=True)
        print(">>> 正在解压原图...")
        img_root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["unzip", "-qq", "-P", "things4all", str(zp), "-d", str(img_root)], check=True)
        os.remove(zp)

    fname_to_path = {fn: os.path.join(rd, fn) for rd, _, fns in os.walk(img_root) for fn in fns if fn.lower().endswith((".jpg", ".jpeg", ".png"))}
    rep_path = {}
    for w, ab in word_to_stims.items():
        for sp in ("A", "B"):
            bn = os.path.basename(ab[sp])
            dst = PHOTO_AB_DIR / f"{w}_Set{sp}_{bn}"
            shutil.copy2(fname_to_path[bn], dst)
            if sp == "A":
                rep_path[w] = dst  # Montage 展示 Set A 的典型代表图

    shutil.rmtree(TMP_IMG)
    print(f"✅ 已保存全部 {len(all_words)*2} 张 Set A & Set B 照片至 {PHOTO_AB_DIR}，临时原图已销毁！")

    # 生成 4 张对比拼图
    for g in groups:
        nw, pw = g["neg_words"], g["pos_words"]
        ncols = max(len(nw), len(pw), 1)
        fig, axes = plt.subplots(2, ncols, figsize=(max(11, ncols * 1.75), 4.8), dpi=180)
        if ncols == 1: axes = axes.reshape(2, 1)
        for ri, (lbl, wl) in enumerate([(g["neg_label"], nw), (g["pos_label"], pw)]):
            for ci in range(ncols):
                ax = axes[ri, ci]
                if ci < len(wl):
                    w = wl[ci]
                    ax.imshow(Image.open(rep_path[w]).convert("RGB"))
                    ax.set_title(w, fontsize=10, fontweight="bold", pad=4)
                    ax.set_xticks([]); ax.set_yticks([])
                    if ci == 0: ax.set_ylabel(lbl, fontsize=10.5, fontweight="bold", labelpad=8)
                else:
                    ax.set_axis_off()
        plt.suptitle(g["title"], fontsize=12, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out_p = MON_OUT_DIR / f"{g['id']}.png"
        plt.savefig(out_p); plt.close(fig)
        print(f"  🖼️ 已生成拼图: {out_p.name}")


if __name__ == "__main__":
    main()
