"""事前学習済みバックボーンによる特徴抽出と、ディスクキャッシュ。

同じ画像・同じ設定の特徴は1回だけ計算し、cache/features/ に保存する。
CV の各 fold や後の実験では保存済みの特徴を使うので、凍結特徴を使う手法は速く回せる。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import ROOT, Item

CACHE_DIR = ROOT / "cache" / "features"
_MODELS: dict = {}


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


class Extractor:
    """timm のモデルで特徴を取り出す。

    pool:
      "cls"   画像全体の特徴（ViT は CLS トークン、CNN は空間平均）→ (N, D)
      "mean"  パッチ特徴の平均 → (N, D)
      "patch" パッチごとの特徴 → (N, P, D)（PatchCore 系の局所的な異常検知用）
    """

    def __init__(self, backbone: str, img_size: int = 224, pretrained: bool = True, hflip_tta: bool = False):
        import timm

        if os.environ.get("HARNESS_OFFLINE_SMOKE") == "1":
            # 重みをダウンロードせずに配管だけ確かめるモード（性能は無意味）
            backbone, pretrained = "resnet18", False
        self.backbone, self.img_size, self.pretrained, self.hflip_tta = backbone, img_size, pretrained, hflip_tta
        self.device = pick_device()
        key = (backbone, img_size, pretrained)
        if key not in _MODELS:
            try:
                m = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=img_size)
            except TypeError:  # CNN は img_size を受け付けない
                m = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
            _MODELS[key] = m.eval().to(self.device)
        self.model = _MODELS[key]
        cfg = getattr(self.model, "pretrained_cfg", {}) or {}
        self.mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)

    # --- 内部処理 ---
    def _tensor(self, paths: list[str]) -> torch.Tensor:
        arrs = []
        for p in paths:
            im = load_image(p).resize((self.img_size, self.img_size), Image.BICUBIC)
            arrs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
        x = torch.stack(arrs)
        return ((x - self.mean) / self.std).to(self.device)

    @torch.no_grad()
    def _forward(self, x: torch.Tensor, pool: str) -> torch.Tensor:
        f = self.model.forward_features(x)
        if f.ndim == 4:  # CNN: (B, C, H, W)
            tokens = f.flatten(2).transpose(1, 2)
            glob = tokens.mean(1)
        else:            # ViT: (B, T, D)
            npt = getattr(self.model, "num_prefix_tokens", 1)
            tokens = f[:, npt:]
            glob = f[:, 0] if npt > 0 else tokens.mean(1)
        if pool == "cls":
            return glob
        if pool == "mean":
            return tokens.mean(1)
        if pool == "patch":
            return tokens
        raise ValueError(pool)

    def _cache_path(self, path: str, pool: str) -> Path:
        st = os.stat(path)
        cfg = json.dumps([self.backbone, self.img_size, self.pretrained, self.hflip_tta, pool])
        h = hashlib.sha1(f"{path}|{st.st_mtime_ns}|{st.st_size}|{cfg}".encode()).hexdigest()
        return CACHE_DIR / h[:2] / f"{h}.npy"

    # --- 公開 API ---
    def extract(self, items: list[Item], pool: str = "cls", batch_size: int = 32) -> np.ndarray:
        out: list = [None] * len(items)
        todo = []
        for i, it in enumerate(items):
            cp = self._cache_path(it.path, pool)
            if cp.exists():
                out[i] = np.load(cp)
            else:
                todo.append(i)
        for b in range(0, len(todo), batch_size):
            idx = todo[b:b + batch_size]
            x = self._tensor([items[i].path for i in idx])
            f = self._forward(x, pool)
            if self.hflip_tta:
                f = (f + self._forward(torch.flip(x, dims=[3]), pool)) / 2
            f = f.float().cpu().numpy().astype(np.float16)
            for j, i in enumerate(idx):
                cp = self._cache_path(items[i].path, pool)
                cp.parent.mkdir(parents=True, exist_ok=True)
                np.save(cp, f[j])
                out[i] = f[j]
        return np.stack(out).astype(np.float32)
