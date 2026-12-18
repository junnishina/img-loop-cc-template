"""手法（methods/*.py）とハーネスのあいだの約束。

各手法ファイルは `class Method(BaseMethod)` を定義する。
- fit(items, ctx): 渡された画像だけで学習する（ラベルは item.label / item.cls）
- score(items, ctx): 1画像につき1つのスコアを返す。**大きいほど NG らしい**
- uses_ng: NG 画像を学習に使う手法なら True（未知の不良への汎化も別途評価される）

fit に渡されない画像（他の fold や test）を、ファイルシステムから直接読んではいけない。

score に渡される画像は、fit で見ていない画像を含み、枚数も決まっていない。
CV の各 fold・未知の不良の評価に加え、最終評価では「開発データ全体で fit → test で score」を1つのプロセスで行う。
モジュール変数などにためた画像ごとの値は、開発データより多い枚数に増えると考える。
画像の枚数を前提にした固定サイズの配列や、上限のある通し番号を作らない（CV では通っても最終評価で落ちる）。
ためるなら、パスをキーにした辞書か、足りなくなったら伸ばす配列にする。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import Item
from .features import Extractor, load_image, pick_device


@dataclass
class Context:
    workdir: Path                 # この実験の出力先（results/<exp_id>/）。中間ファイルはここへ
    seed: int = 0
    device: torch.device = field(default_factory=pick_device)

    def extractor(self, backbone: str, img_size: int = 224, pretrained: bool = True, hflip_tta: bool = False) -> Extractor:
        return Extractor(backbone, img_size=img_size, pretrained=pretrained, hflip_tta=hflip_tta)

    @staticmethod
    def load_image(path: str):
        return load_image(path)

    def seed_everything(self, seed: int | None = None) -> None:
        s = self.seed if seed is None else seed
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)


class BaseMethod:
    uses_ng: bool = False

    def fit(self, items: list[Item], ctx: Context) -> None:
        raise NotImplementedError

    def score(self, items: list[Item], ctx: Context) -> np.ndarray:
        raise NotImplementedError
