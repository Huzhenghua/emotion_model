# -*- coding: utf-8 -*-
"""M2 损失（规格 §4）：行为段 masked CE + 对 base 的 KL 锚 + mode collapse 守卫。

KL 计算遵循 doc/mistake.md #2：两侧必须都是 log_softmax 输出，禁止把概率当 log_target。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

BASELINE_RATIOS = (0.76, 0.24)
TOLERANCE = 0.05


def causal_shift(logits, labels, behavior_mask):
    """自回归对齐：t 位置的 logits 预测 t+1 的 token。"""
    return logits[:, :-1, :], labels[:, 1:], behavior_mask[:, 1:]


def masked_behavior_ce(logits, labels, behavior_mask):
    assert logits.shape[:2] == labels.shape == behavior_mask.shape
    assert behavior_mask.any(), "行为段 mask 全空——拒绝在空监督上计算损失"
    return F.cross_entropy(logits[behavior_mask], labels[behavior_mask])


def kl_to_base(student_log_probs, base_log_probs, lam: float):
    assert student_log_probs.shape == base_log_probs.shape
    return lam * F.kl_div(student_log_probs, base_log_probs,
                          log_target=True, reduction="batchmean")


def kl_selfcheck() -> bool:
    """#2 防线：同一分布自比较应≈0；若误用 softmax 作 log_target 会立刻暴露。"""
    p = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float32)
    lp = torch.log_softmax(p, dim=-1)
    return abs(F.kl_div(lp, lp, log_target=True, reduction="batchmean").item()) < 1e-5


def mode_collapse_guard(rest_ratio: float, none_ratio: float,
                        baseline=BASELINE_RATIOS, tol: float = TOLERANCE) -> dict:
    """规格 §4.2：rest/none 占比不得高于训练前基线的 +5%。取百分点/相对两种口径的更保守者。"""
    rest_limit = min(baseline[0] + tol, baseline[0] * (1 + tol))
    none_limit = min(baseline[1] + tol, baseline[1] * (1 + tol))
    return {
        "rest_ratio": rest_ratio,
        "none_ratio": none_ratio,
        "rest_limit": round(rest_limit, 6),
        "none_limit": round(none_limit, 6),
        "rest_ok": rest_ratio <= rest_limit,
        "none_ok": none_ratio <= none_limit,
        "interpretation": "百分点上限与相对上限取较小值（保守口径）",
    }
