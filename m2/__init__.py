# -*- coding: utf-8 -*-
"""M2 行为通道工程包。

唯一合法规格依据：doc/plan/m2_training_spec.md（独立哈希锚定，冻结）。
本包 CPU 段可完整验证；GPU 段须在 CUDA 到位后以 STEPS=3 冒烟，读数未过裁决不得发车。
"""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SPEC = "doc/plan/m2_training_spec.md"
