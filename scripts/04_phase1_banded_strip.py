# -*- coding: utf-8 -*-
"""04_phase1_banded_strip.py — Set A/B (6v6) 嵌套 5 折三块对偶 Banded Ridge 剥离回归。"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
sys.path.insert(0, str(ROOT / "scripts"))
import project_config as cfg
from core_utils import kfold_indices, save_json

def generate_simplex_grid_3(steps: int = 10) -> np.ndarray:
    return np.asarray([(i/steps, j/steps, (steps-i-j)/steps) for i in range(steps+1) for j in range(steps+1-i)], dtype=np.float64)

def build_fold_kernels(blocks_tr, blocks_ev, modes):
    k_trs, k_evs, trs = [], [], []
    n_tr = blocks_tr[0].shape[0]
    for xt_b, xe_b, mode in zip(blocks_tr, blocks_ev, modes):
        sd = xt_b.std(axis=0); keep = sd >= 1e-12
        if not np.any(keep):
            k_trs.append(np.zeros((n_tr, n_tr))); k_evs.append(np.zeros((xe_b.shape[0], n_tr))); trs.append(0.0); continue
        xt, xe = xt_b[:, keep], xe_b[:, keep]; mu = xt.mean(0, keepdims=True)
        zt, ze = xt - mu, xe - mu
        if mode == "zscore": zt, ze = zt / sd[keep][None, :], ze / sd[keep][None, :]
        ktr, kev = zt @ zt.T, ze @ zt.T; ts = float(np.trace(ktr) / n_tr)
        if ts < 1e-12: k_trs.append(np.zeros_like(ktr)); k_evs.append(np.zeros_like(kev)); trs.append(0.0)
        else: k_trs.append(ktr / ts); k_evs.append(kev / ts); trs.append(ts)
    return k_trs, k_evs, trs

def main() -> None:
    fmri = np.load(cfg.FMRI_CE_PATH, allow_pickle=True)
    feat = np.load(cfg.FEAT_CE_PATH, allow_pickle=True)
    sem = np.load(cfg.SEM_P0_PATH, allow_pickle=True)
    c53 = sem["category53_binary"].astype(np.float64)
    folds = kfold_indices(len(fmri["concepts"]), cfg.N_OUTER, True, cfg.SEED)
    grid = generate_simplex_grid_3(10)
    dino = {sp: np.hstack([feat[f"{k}_{sp}"].astype(np.float64) for k in ("dinov2_block8_cls", "dinov2_last_cls", "dinov2_last_patch_mean")]) for sp in cfg.SPLITS}
    rows = []
    for roi in cfg.ROIS:
        for sub in cfg.SUBJECTS:
            for sp in cfg.SPLITS:
                c_npz, c_json = cfg.CACHE_P1_DIR / f"p1_{roi}_{sub}_{sp}.npz", cfg.CACHE_P1_DIR / f"p1_{roi}_{sub}_{sp}.json"
                if c_npz.is_file() and c_json.is_file():
                    import json; rows.append(json.loads(c_json.read_text())); continue
                y, v1 = fmri[f"{sub}_{roi}_{sp}"].astype(np.float64), fmri[f"{sub}_evc_{sp}"].astype(np.float64)
                blks, modes = [v1, dino[sp], c53], ("zscore", "zscore", "center_only")
                pred = np.zeros_like(y)
                for fn, (tr, te) in enumerate(folds, 1):
                    in_f = kfold_indices(len(tr), cfg.N_INNER, True, cfg.SEED + fn)
                    sse = np.zeros((len(grid), len(cfg.ALPHAS_P1), y.shape[1]))
                    for itr, iva in in_f:
                        kt, kv, ts = build_fold_kernels([b[tr[itr]] for b in blks], [b[tr[iva]] for b in blks], modes)
                        ym = y[tr[itr]].mean(0, keepdims=True); yt, yv = y[tr[itr]] - ym, y[tr[iva]] - ym
                        for gi, g in enumerate(grid):
                            if any(g[m] > 0 and ts[m] < 1e-12 for m in range(3)): sse[gi] = np.inf; continue
                            ev, q = np.linalg.eigh(sum(g[m]*kt[m] for m in range(3))); ev = np.maximum(ev, 0.0)
                            u, b = q.T @ yt, sum(g[m]*kv[m] for m in range(3)) @ q
                            for ai, al in enumerate(cfg.ALPHAS_P1):
                                sse[gi, ai] += np.sum((b @ (u / (ev[:, None] + float(al))) - yv) ** 2, axis=0)
                    bf = np.argmin(sse.reshape(-1, y.shape[1]), axis=0); bg, ba = bf // len(cfg.ALPHAS_P1), bf % len(cfg.ALPHAS_P1)
                    kt, ke, _ = build_fold_kernels([b[tr] for b in blks], [b[te] for b in blks], modes)
                    ymo = y[tr].mean(0, keepdims=True); yto = y[tr] - ymo
                    for gi in np.unique(bg):
                        g = grid[gi]; ev, q = np.linalg.eigh(sum(g[m]*kt[m] for m in range(3))); ev = np.maximum(ev, 0.0)
                        bte = sum(g[m]*ke[m] for m in range(3)) @ q
                        for ai in np.unique(ba[bg == gi]):
                            vm = (bg == gi) & (ba == ai)
                            pred[np.ix_(te, np.flatnonzero(vm))] = ymo[:, vm] + bte @ ((q.T @ yto[:, vm]) / (ev[:, None] + float(cfg.ALPHAS_P1[ai])))
                res = y - pred; ssr = np.sum(res**2, 0); sst = np.sum((y - y.mean(0, keepdims=True))**2, 0); vr2 = 1.0 - ssr/(sst+1e-12)
                meta = {"roi": roi, "subject": sub, "split": sp, "n_voxels": int(y.shape[1]), "mean_voxel_oos_r2": float(vr2.mean()), "global_oos_r2": float(1.0 - ssr.sum()/(sst.sum()+1e-12))}
                np.savez_compressed(c_npz, oos_residual=res.astype(np.float32), voxel_oos_r2=vr2.astype(np.float32))
                save_json(meta, c_json); rows.append(meta)
    pd.DataFrame(rows).to_csv(cfg.RES_P1_DIR / "phase1_halfsplit_summary.csv", index=False, encoding=cfg.CSV_ENCODING)
    print("Phase 1 剥离完成!")

if __name__ == "__main__":
    main()
