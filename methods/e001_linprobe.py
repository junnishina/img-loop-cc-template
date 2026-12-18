"""e001: 少数の NG も使う線形分類（リニアプローブ、比較用ベースライン）

- e000 と同じ凍結特徴に、ロジスティック回帰を学習する
- OK と NG の件数差は class_weight="balanced" で補う
- 学習に使った種類の不良には強いが、未知の不良（unseen_ng_auc）には弱くなりやすい。
  e000 との差を見ると「NG を学習に使う価値」がわかる
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness.api import BaseMethod

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
IMG_SIZE = 224
C = 0.1  # 正則化の強さ（小さいほど強い）。少数データなので強めにしておく


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class Method(BaseMethod):
    uses_ng = True

    def fit(self, items, ctx):
        self.ext = ctx.extractor(BACKBONE, img_size=IMG_SIZE)
        X = l2norm(self.ext.extract(items, pool="cls"))
        y = np.array([it.label for it in items])
        self.clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=5000),
        )
        self.clf.fit(X, y)

    def score(self, items, ctx):
        X = l2norm(self.ext.extract(items, pool="cls"))
        return self.clf.decision_function(X)
