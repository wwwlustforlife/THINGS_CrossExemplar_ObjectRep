# -*- coding: utf-8 -*-
"""全局统一配置: 路径、随机种子、目标脑区与模型参数。"""
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_META_DIR = PROJECT_ROOT / "data" / "metadata"
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "local_assets"

RES_ROI_DIR = RESULTS_DIR / "00_roi_selection"
RES_P1_DIR = RESULTS_DIR / "01_phase1_stripping"
RES_P2_DIR = RESULTS_DIR / "02_phase2_audit"
RES_S3_DIR = RESULTS_DIR / "03_stage3_structure"
RES_P4_DIR = RESULTS_DIR / "04_phase4_attribution"

CACHE_P1_DIR = ASSETS_DIR / "cache_phase1"
CACHE_P2_DIR = ASSETS_DIR / "cache_phase2"
CACHE_S3_DIR = ASSETS_DIR / "cache_stage3"
MONTAGE_DIR = ASSETS_DIR / "montages"

FMRI_CE_PATH = ASSETS_DIR / "things_fmri_3subs_setA_setB_loc_vvc_v1.npz"
FEAT_CE_PATH = ASSETS_DIR / "things_720_setA_setB_all_visual_features.npz"
SEM_P0_PATH = ASSETS_DIR / "things_720_aligned_semantic_matrices.npz"
T66_SBERT_PATH = ASSETS_DIR / "things_720_t66_and_sbert.npz"
CLIP_TXT_PATH = ASSETS_DIR / "things_720_clip_l14_resnet_l1l2_features.npz"

ROIS = ["loc", "vvc"]
SUBJECTS = ["sub01", "sub02", "sub03"]
SPLITS = ["A", "B"]

# 6 组严格跨被试 + 跨图片核心实验配对
CROSS_EX_PAIRS = [
    ("sub01_A", "sub02_B"), ("sub01_B", "sub02_A"),
    ("sub01_A", "sub03_B"), ("sub01_B", "sub03_A"),
    ("sub02_A", "sub03_B"), ("sub02_B", "sub03_A"),
]
# 同图 6v6 对照配对
WITHIN_EX_PAIRS = [
    ("sub01_A", "sub02_A"), ("sub01_B", "sub02_B"),
    ("sub01_A", "sub03_A"), ("sub01_B", "sub03_B"),
    ("sub02_A", "sub03_A"), ("sub02_B", "sub03_B"),
]
# 同人跨图基准
WITHIN_SUB_PAIRS = [
    ("sub01_A", "sub01_B"), ("sub02_A", "sub02_B"), ("sub03_A", "sub03_B"),
]

SEED = 42
N_OUTER = 5
N_INNER = 5
ALPHAS_P1 = np.logspace(-2, 7, 25)
ALPHAS_P4 = np.logspace(-2, 6, 17)
CSV_ENCODING = "utf-8-sig"
