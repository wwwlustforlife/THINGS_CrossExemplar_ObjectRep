# -*- coding: utf-8 -*-
"""02_extract_visual_features.py — Set A/B 分离提取 DINOv2 (3层), ResNet50 (L1-L4) 与 CLIP-L/14 (Image/Text)。"""
from __future__ import annotations
import os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
import project_config as cfg

def main() -> None:
    if cfg.FEAT_CE_PATH.is_file():
        print(f"已存在目标视觉特征文件，跳过重算: {cfg.FEAT_CE_PATH}")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split_df = pd.read_csv(cfg.DATA_META_DIR / "cross_exemplar_split_manifest.csv")
    concepts = np.sort(split_df["concept"].unique())

    tmp_img = Path("/tmp/ce_imgs")
    img_root = tmp_img / "things_images"
    if not img_root.exists():
        tmp_img.mkdir(parents=True, exist_ok=True)
        zp = tmp_img / "images_THINGS.zip"
        subprocess.run(["osf", "-p", "jum2f", "fetch", "osfstorage/images_THINGS.zip", str(zp)], check=True)
        subprocess.run(["unzip", "-qq", "-P", "things4all", str(zp), "-d", str(img_root)], check=True)
        os.remove(zp)

    fname_to_path = {fn: os.path.join(rd, fn) for rd, _, fns in os.walk(img_root) for fn in fns if fn.lower().endswith((".jpg", ".jpeg", ".png"))}
    paths_by_sp = {}
    for sp in ("A", "B"):
        c_to_s = split_df[split_df["split"] == sp].groupby("concept")["stimulus"].apply(lambda s: sorted(s.tolist())).to_dict()
        paths_by_sp[sp] = [fname_to_path[os.path.basename(st)] for c in concepts for st in c_to_s[str(c)]]

    class ImgDS(Dataset):
        def __init__(self, paths, tf): self.paths, self.tf = paths, tf
        def __len__(self): return len(self.paths)
        def __getitem__(self, idx): return self.tf(Image.open(self.paths[idx]).convert("RGB"))

    out = {"concepts": concepts}
    rn_w = models.ResNet50_Weights.IMAGENET1K_V2
    rn = models.resnet50(weights=rn_w).to(device).eval()
    acts = {}
    hooks = [getattr(rn, f"layer{i}").register_forward_hook(lambda _, __, o, k=f"l{i}": acts.__setitem__(k, o.mean((2,3)).cpu().numpy())) for i in range(1, 5)]
    for sp in ("A", "B"):
        ls = {f"l{i}": [] for i in range(1, 5)}
        with torch.inference_mode():
            for xb in DataLoader(ImgDS(paths_by_sp[sp], rn_w.transforms()), batch_size=64):
                rn(xb.to(device))
                for k in ls: ls[k].append(acts[k])
        for i in range(1, 5):
            out[f"resnet50_layer{i}_{sp}"] = np.vstack(ls[f"l{i}"]).reshape(720, 6, -1).mean(1).astype(np.float32)
    for h in hooks: h.remove()
    del rn

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval()
    dtf = transforms.Compose([transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    for sp in ("A", "B"):
        b8, lc, lp = [], [], []
        with torch.inference_mode():
            for xb in DataLoader(ImgDS(paths_by_sp[sp], dtf), batch_size=64):
                ly = dino.get_intermediate_layers(xb.to(device), n=12, return_class_token=True)
                b8.append(ly[7][1].cpu().numpy()); lc.append(ly[11][1].cpu().numpy()); lp.append(ly[11][0].mean(1).cpu().numpy())
        out[f"dinov2_block8_cls_{sp}"] = np.vstack(b8).reshape(720, 6, -1).mean(1).astype(np.float32)
        out[f"dinov2_last_cls_{sp}"] = np.vstack(lc).reshape(720, 6, -1).mean(1).astype(np.float32)
        out[f"dinov2_last_patch_mean_{sp}"] = np.vstack(lp).reshape(720, 6, -1).mean(1).astype(np.float32)
    del dino

    clip_m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    for sp in ("A", "B"):
        cs = []
        with torch.inference_mode():
            for st in range(0, len(paths_by_sp[sp]), 64):
                inp = clip_p(images=[Image.open(p).convert("RGB") for p in paths_by_sp[sp][st:st+64]], return_tensors="pt").to(device)
                e = clip_m.visual_projection(clip_m.vision_model(pixel_values=inp["pixel_values"]).pooler_output)
                cs.append((e / e.norm(dim=-1, keepdim=True).clamp(min=1e-12)).cpu().numpy())
        out[f"clip_image_l14_{sp}"] = np.vstack(cs).reshape(720, 6, -1).mean(1).astype(np.float32)
    shutil.rmtree(tmp_img)
    np.savez_compressed(cfg.FEAT_CE_PATH, **out)

if __name__ == "__main__":
    main()
