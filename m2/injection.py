# -*- coding: utf-8 -*-
"""M2 注入层（规格 §3）：A1 装置原样复用 + 三个注入 token。

A1 状态向量函数逐字抄自 m1/m1_injection_scan.py，不改参数、不改维度、不改归一化。
训练与验收共用 injection_from_state()，防"训练格式≠验收格式"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v2.doc_paths import ROOT  # noqa: E402
from v2.journal import Journal  # noqa: E402
from v2.ledger import Ledger  # noqa: E402

# 2026-12-03：仓库根经 v2/doc_paths.py 取得（云端即 /workspace，同一路径）
M1_SCAN = ROOT / "m1/m1_injection_scan.py"
JOURNAL_V4 = ROOT / "m1/m1_mechanism_journal_v4.jsonl"

A1_SNIPPET = '''def normalize_state(d):
    v = torch.tensor([d["arousal"], (d["valence"] + 1) / 2, d["stress"], d["fatigue"]],
                     dtype=torch.float32)
    return v * 2 - 1'''

INJECTION_TOKENS = ("inj_valence", "inj_fatigue", "inj_balance")


def verify_a1_verbatim() -> bool:
    """结构校验：M1 A1 函数体在本文件中逐字存在（不是改装版）。"""
    return A1_SNIPPET in M1_SCAN.read_text(encoding="utf-8") and A1_SNIPPET in Path(__file__).read_text(encoding="utf-8")


def normalize_state(d):
    v = torch.tensor([d["arousal"], (d["valence"] + 1) / 2, d["stress"], d["fatigue"]],
                     dtype=torch.float32)
    return v * 2 - 1


def state_from_journal(path: Path = JOURNAL_V4) -> dict:
    j = Journal(path)
    ok, bad = j.verify()
    assert ok, f"journal 哈希链损坏于 {bad[:3]}，拒绝注入"
    state = dict(j.last()["state"])
    assert set(state) == {"arousal", "valence", "stress", "fatigue"}
    return state


def balance_summary_bucket(path: Path = JOURNAL_V4) -> int:
    """账本余额摘要 token：只用合法事件计数分桶，遵守 R4/R5（不读总量、不预支信号）。"""
    led = Ledger(Journal(path))
    return min(4, len(led.events()))


def injection_from_state(state: dict, balance_bucket: int) -> dict:
    vec = normalize_state(state)
    valence_bucket = int(round((state["valence"] + 1) * 4))
    fatigue_bucket = int(round(state["fatigue"] * 4))
    assert 0 <= valence_bucket <= 8 and 0 <= fatigue_bucket <= 4
    assert 0 <= balance_bucket <= 4
    return {
        "vector": [round(float(x), 6) for x in vec.tolist()],
        "tokens": {
            "inj_valence": valence_bucket,
            "inj_fatigue": fatigue_bucket,
            "inj_balance": balance_bucket,
        },
        "format_version": "A1-verbatim+3bucket-v1",
    }
