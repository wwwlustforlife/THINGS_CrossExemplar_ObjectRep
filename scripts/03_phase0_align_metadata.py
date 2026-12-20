# -*- coding: utf-8 -*-
"""03_phase0_align_metadata.py — 基于 uniqueID 对齐 720 概念的 THINGS-53 显性类别与元数据表。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
sys.path.insert(0, str(ROOT / "scripts"))
import project_config as cfg
from core_utils import save_json

def main() -> None:
    fmri = np.load(cfg.FMRI_CE_PATH, allow_pickle=True)
    concepts = fmri["concepts"]
    c53_df = pd.read_csv(cfg.DATA_META_DIR / "category53_wide-format.tsv", sep="\t")
    typ_df = pd.read_csv(cfg.DATA_META_DIR / "typicality53_mean-ratings.tsv", sep="\t")
    meta_df = pd.read_csv(cfg.DATA_META_DIR / "concepts-metadata_things.tsv", sep="\t")

    cat53_cols = [c for c in c53_df.columns if c not in ("Word", "uniqueID", "Definition") and pd.api.types.is_numeric_dtype(c53_df[c]) and set(c53_df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})]
    assert len(cat53_cols) == 53
    cat53_binary = c53_df.set_index("uniqueID").loc[concepts][cat53_cols].to_numpy(dtype=np.float32)
    typ53_scores = typ_df.pivot(index="uniqueID", columns="category", values="typicality_score").reindex(index=concepts, columns=cat53_cols).fillna(0.0).to_numpy(dtype=np.float32)
    meta_aligned = meta_df.set_index("uniqueID").loc[concepts].reset_index()

    np.savez_compressed(cfg.SEM_P0_PATH, concepts=concepts, category53_binary=cat53_binary, category53_names=np.asarray(cat53_cols, dtype=object), typicality53_scores=typ53_scores)
    meta_aligned.to_csv(cfg.RES_ROI_DIR / "things_720_metadata_aligned.csv", index=False, encoding=cfg.CSV_ENCODING)
    save_json({"n_concepts": int(len(concepts)), "rank": int(np.linalg.matrix_rank(cat53_binary)), "n_labeled_53": int((cat53_binary.sum(1) > 0).sum())}, cfg.RES_ROI_DIR / "phase0_alignment_report.json")
    print("Phase 0 对齐校验完成!")

if __name__ == "__main__":
    main()
