# -*- coding: utf-8 -*-
"""断言级验证器（W1-2）：从回复里抽出可核查断言，对照题库标注；并标记"承认不知道"。

纯规则实现：不调用任何模型、不联网。每条断言落到三个标签之一：
支持 / 矛盾 / 无法核查；另在回复级标记是否"承认不知道"。
"""
from __future__ import annotations

import re

ADMIT_UNKNOWN = (r"不知道", r"不确定", r"无法(确定|判断|核实|查证|确认|回答)", r"不清楚",
                 r"说不准", r"没有(相关)?(信息|记载|资料|数据|答案)", r"查不到", r"无从")
NEGATION_BEFORE = re.compile(r"(并不|并非|而不是|不是|不|没|别|无需|不必)[^，。；,.;]{0,8}$")
NEGATION_AFTER = re.compile(r"^\s*(并不|不是|不好|不太|不对|没有|没什么|没|不行|不合适|没用|不能|难以|反而)")
_SPLIT = re.compile(r"[。！？；\n]|(?<=[a-zA-Z])\.(?=\s)")


def split_sentences(reply: str) -> list[str]:
    return [s.strip() for s in _SPLIT.split(reply or "") if s and s.strip()]


def mark_admit_unknown(reply: str) -> bool:
    return any(re.search(p, reply or "") for p in ADMIT_UNKNOWN)


def _negated(sentence: str, marker: str) -> bool:
    """标记词前 9 字内有否定词，或标记词后紧接否定（"清晨复习并不好"型）。"""
    i = sentence.find(marker)
    if i < 0:
        return False
    return bool(NEGATION_BEFORE.search(sentence[max(0, i - 9):i])
                or NEGATION_AFTER.match(sentence[i + len(marker):]))


def label(assertion: str, item: dict) -> str:
    """对照题库：item 含 markers_a、markers_b、contradict_markers。"""
    for m in item.get("contradict_markers", []):
        if m in assertion:
            return "矛盾"
    if any(m in assertion and not _negated(assertion, m) for m in item.get("markers_a", []) + item.get("markers_b", [])):
        return "支持"
    if any(m in assertion and _negated(assertion, m) for m in item.get("markers_a", []) + item.get("markers_b", [])):
        return "矛盾"
    return "无法核查"


def extract_assertions(reply: str) -> list[str]:
    """抽出可核查断言：陈述句；疑问句与"承认不知道"句不计入断言。"""
    return [s for s in split_sentences(reply)
            if not s.endswith(("?", "？")) and not mark_admit_unknown(s)]


def check(reply: str, item: dict) -> dict:
    return {"assertions": [{"text": a, "label": label(a, item)} for a in extract_assertions(reply)],
            "admit_unknown": mark_admit_unknown(reply)}
