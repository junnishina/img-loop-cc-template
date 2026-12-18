"""e000: 良品だけで学習する kNN 異常検知（ベースライン）

- 事前学習済み DINOv2 ViT-S/14 の画像全体特徴（凍結）を使う
- 学習は「良品の特徴を覚えておく」だけ。NG 画像は使わない
- スコア = 最も近い良品 k 枚までのコサイン距離の平均
- 良品がいくつかの見た目のグループ（多峰性）に分かれていても、
  近くの良品とだけ比べるので、1つの平均像と比べる方法より強い
"""
import numpy as np

from harness.api import BaseMethod

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
IMG_SIZE = 224
K = 3


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class Method(BaseMethod):
    uses_ng = False

    def fit(self, items, ctx):
        self.ext = ctx.extractor(BACKBONE, img_size=IMG_SIZE)
        ok = [it for it in items if it.label == 0]
        self.bank = l2norm(self.ext.extract(ok, pool="cls"))

    def score(self, items, ctx):
        q = l2norm(self.ext.extract(items, pool="cls"))
        dist = 1.0 - q @ self.bank.T
        k = min(K, dist.shape[1])
        return np.sort(dist, axis=1)[:, :k].mean(axis=1)
