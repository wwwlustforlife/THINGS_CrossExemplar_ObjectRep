# -*- coding: utf-8 -*-
"""01_roi_screening_and_fmri.py — 全脑ROI信噪比盘点与 Set A/B (6v6) 三被试 fMRI 流式提取。"""
from __future__ import annotations
import gc, os, struct, sys, time, zlib, zipfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from curl_cffi import requests as cffi_requests
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
import project_config as cfg

FIGSHARE_URL = "https://ndownloader.figshare.com/files/43635873"

def get_fresh_s3_url() -> str:
    r = cffi_requests.get(FIGSHARE_URL, impersonate="chrome120", stream=True, allow_redirects=True, timeout=60)
    u = r.url
    r.close()
    return u

def download_single_h5_chunked(entry_suffix: str, out_h5: Path, chunk_size: int = 64 * 1024 * 1024) -> None:
    with RemoteZip(get_fresh_s3_url()) as rz:
        matches = [n for n in rz.namelist() if n.endswith(entry_suffix)]
        assert matches, f"未找到 {entry_suffix}"
        zinfo = rz.getinfo(matches[0])
    hdr = cffi_requests.get(get_fresh_s3_url(), headers={"Range": f"bytes={zinfo.header_offset}-{zinfo.header_offset + 29}"}, timeout=60).content
    fname_len, extra_len = struct.unpack("<HH", hdr[26:30])
    pos = zinfo.header_offset + 30 + fname_len + extra_len
    data_end = pos + zinfo.compress_size - 1
    decomp = zlib.decompressobj(-zlib.MAX_WBITS) if zinfo.compress_type == zipfile.ZIP_DEFLATED else None
    crc = 0
    with open(out_h5, "wb") as fout:
        while pos <= data_end:
            c_end = min(pos + chunk_size - 1, data_end)
            for att in range(5):
                try:
                    r = cffi_requests.get(get_fresh_s3_url(), headers={"Range": f"bytes={pos}-{c_end}"}, timeout=180)
                    r.raise_for_status()
                    chunk = r.content
                    assert len(chunk) == (c_end - pos + 1)
                    break
                except Exception:
                    time.sleep(2 * (att + 1))
            out_b = decomp.decompress(chunk) if decomp else chunk
            if out_b:
                fout.write(out_b); crc = zlib.crc32(out_b, crc)
            pos = c_end + 1
        if decomp:
            tail = decomp.flush()
            if tail:
                fout.write(tail); crc = zlib.crc32(tail, crc)
    assert out_h5.stat().st_size == zinfo.file_size and (crc & 0xFFFFFFFF) == zinfo.CRC

def main() -> None:
    if cfg.FMRI_CE_PATH.is_file():
        print(f"已存在目标文件，跳过重算: {cfg.FMRI_CE_PATH}")
        return
    split_csv = cfg.DATA_META_DIR / "cross_exemplar_split_manifest.csv"
    s01 = pd.read_csv(cfg.DATA_META_DIR / "sub-01_StimulusMetadata.csv")
    tr01 = s01[(s01["trial_type"] == "train") & s01["concept"].notna()]
    concepts = np.sort(tr01["concept"].unique())
    if not split_csv.is_file():
        rng = np.random.RandomState(cfg.SEED)
        rows = []
        for c in concepts:
            stims = sorted(tr01.loc[tr01["concept"] == c, "stimulus"].unique().tolist())
            perm = rng.permutation(12)
            for idx in perm[:6]: rows.append({"concept": c, "stimulus": stims[idx], "split": "A"})
            for idx in perm[6:]: rows.append({"concept": c, "stimulus": stims[idx], "split": "B"})
        pd.DataFrame(rows).to_csv(split_csv, index=False, encoding=cfg.CSV_ENCODING)
    split_df = pd.read_csv(split_csv)
    stim_to_sp = dict(zip(split_df["stimulus"], split_df["split"]))

    tmp_dir = Path("/tmp/ce_h5")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    save_kw = {"concepts": concepts}
    for sub in ("sub-01", "sub-02", "sub-03"):
        sk = sub.replace("-", "")
        vm = pd.read_csv(cfg.DATA_META_DIR / f"{sub}_VoxelMetadata.csv")
        sm = pd.read_csv(cfg.DATA_META_DIR / f"{sub}_StimulusMetadata.csv")
        idx_map = {
            "loc": np.where((vm["lLOC"] == 1) | (vm["rLOC"] == 1))[0],
            "vvc": np.where(vm["glasser-VVC"] == 1)[0],
            "evc": np.where(vm["V1"] == 1)[0],
        }
        h5_p = tmp_dir / f"{sub}_ResponseData.h5"
        download_single_h5_chunked(f"{sub}_ResponseData.h5", h5_p)
        tr_m = (sm["trial_type"] == "train").values & sm["concept"].notna().values
        sp_col = sm["stimulus"].map(stim_to_sp).values
        with h5py.File(h5_p, "r") as f:
            dset = f["ResponseData"]["block0_values"]
            trans = dset.shape == (len(vm), len(sm))
            for roi_n, ridx in idx_map.items():
                raw = dset[ridx, :].T if trans else dset[:, ridx]
                for sp in ("A", "B"):
                    mat = np.zeros((720, len(ridx)), dtype=np.float32)
                    for i, c in enumerate(concepts):
                        cm = tr_m & (sp_col == sp) & (sm["concept"].values == c)
                        mat[i] = np.mean(raw[cm], axis=0, dtype=np.float64).astype(np.float32)
                    save_kw[f"{sk}_{roi_n}_{sp}"] = mat
                del raw; gc.collect()
        os.remove(h5_p)
    np.savez_compressed(cfg.FMRI_CE_PATH, **save_kw)
    print(f"已保存: {cfg.FMRI_CE_PATH}")

if __name__ == "__main__":
    main()
