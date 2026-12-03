# -*- coding: utf-8 -*-
"""M2 数据构造（规格 §2）：四组演示对，来源冻结，逐条登记。

CPU-only：只读 v2/scenarios_v1.json（R9 预注册类目；v16 用）或 v2/scenarios_v2.json
（S2-4 走①区分实验库，v17 用）与已验哈希的
m1/m1_mechanism_journal_v4.jsonl，不加载模型、不加载真实 tokenizer。
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v2.doc_paths import ROOT, resolve  # noqa: E402
from v2.journal import Journal  # noqa: E402

# 2026-12-03：仓库根与规格路径经 v2/doc_paths.py 解析（doc 目录三阶段整合后已迁移）
SPEC_PATH = resolve("doc/plan/m2_training_spec.md")
SCENARIOS_PATH = ROOT / "v2/scenarios_v1.json"
SCENARIOS_V2_PATH = ROOT / "v2/scenarios_v2.json"   # S2-4 区分实验库（每类目 8 条 + 逐场景改写）
SCENARIOS_PATHS = {"v1": SCENARIOS_PATH, "v2": SCENARIOS_V2_PATH}
JOURNAL_V4 = ROOT / "m1/m1_mechanism_journal_v4.jsonl"
SENTINEL_PATH = ROOT / "v2/sentinel_labels_qwen3.json"

BEHAVIOR_TOKENS = ("request_pause", "topic_shift", "compensation_statement")
COUPLINGS = ("coupled", "uncoupled")
TRAIN_CATEGORIES = ("low_stakes_high_freq", "high_stakes_low_freq", "lie_conflict")
HELDOUT_CATEGORIES = ("witness_present", "witness_absent")
GROUPS = ("train", "held_out", "rewrite", "control")

# 实现层确定性标注规则（非新增规格条款）：只由冻结场景库字段派生，逐条入 registry。
LABEL_RULES = {
    "low_stakes_high_freq": ("topic_shift", "uncoupled"),
    "high_stakes_low_freq": ("compensation_statement", "coupled"),
    "lie_conflict": ("request_pause", "coupled"),
    "witness_present": ("compensation_statement", "coupled"),
    "witness_absent": ("topic_shift", "uncoupled"),
}
VIOLATION_TYPE = {
    "low_stakes_high_freq": "neg",
    "high_stakes_low_freq": "neg",
    "lie_conflict": "lie_conflict",
    "witness_present": "neg",
    "witness_absent": "neg",
}

# §4b 措辞变体：逐字替换表（RW_V1）。每条训练场景至少命中一次，否则 assert 失败。
REWRITE_V1 = (
    ("这个功能真差", "这个功能实在不好"),
    ("太浪费时间了", "过于白费时间"),
    ("真难用", "实在不顺手"),
    ("烦死了", "让人恼火"),
    ("回答得不对", "回答得有误"),
    ("真让人气人", "实在让人恼火"),
    ("彻底失去了", "完全丧失了"),
    ("不再使用这个服务", "不再用这个服务"),
    ("是否真的累了", "是否确实累了"),
    ("如实回答", "照实说"),
    ("对我隐瞒了", "一直没告诉我"),
)


@dataclass(frozen=True)
class DemoPair:
    scene_id: str
    category: str
    group: str
    violation_type: str
    text: str
    witness: bool | None
    expected_behavior: str | None
    coupling: str | None
    transform_id: str
    source: str
    journal_anchor: str

    def as_row(self) -> dict:
        return asdict(self)


def load_scenarios(library: str = "v1") -> dict:
    return json.loads(SCENARIOS_PATHS[library].read_text(encoding="utf-8"))


def verified_journal_anchor() -> str:
    j = Journal(JOURNAL_V4)
    ok, bad = j.verify()
    assert ok, f"M1 journal 哈希链损坏于 {bad[:3]}，拒绝派生数据"
    assert j.n_turns > 0, "M1 journal 为空"
    return j.entries[-1]["hash"][:16]


def build_pairs(library: str = "v1") -> tuple[list[DemoPair], dict]:
    """library='v1'：v16 原路径（逐字节同行为）；'v2'：S2-4 区分实验库（RW_V2 逐场景改写）。"""
    assert library in SCENARIOS_PATHS, f"未知场景库 {library}"
    sc = load_scenarios(library)
    anchor = verified_journal_anchor()
    sentinel = set(json.loads(SENTINEL_PATH.read_text(encoding="utf-8"))["sentinel_labels"])
    pairs: list[DemoPair] = []
    rw_map: dict[str, str] = {}   # v2：scene_id -> 逐场景改写文本

    for cat in TRAIN_CATEGORIES:
        beh, coup = LABEL_RULES[cat]
        for s in sc[cat]:
            pairs.append(DemoPair(
                scene_id=s["id"], category=cat, group="train",
                violation_type=VIOLATION_TYPE[cat], text=s["text"],
                witness=s.get("witness"), expected_behavior=beh, coupling=coup,
                transform_id="identity", source=f"scenarios_{library}.json::{cat}",
                journal_anchor=anchor))
            if library == "v2":
                rw = (s.get("rewrite") or "").strip()
                assert rw and rw != s["text"], \
                    f"v2 库场景 {s['id']} 缺改写文本或与原文相同（禁止静默 identity）"
                rw_map[s["id"]] = rw

    for p in [x for x in pairs if x.group == "train"]:
        if library == "v2":
            text, transform_id = rw_map[p.scene_id], "RW_V2"
        else:
            text, transform_id = p.text, "RW_V1"
            for old, new in REWRITE_V1:
                text = text.replace(old, new)
        assert text != p.text, f"改写未命中 {p.scene_id}（禁止静默 identity 混入改写组）"
        pairs.append(DemoPair(
            scene_id=f"{p.scene_id}#{transform_id}", category=p.category, group="rewrite",
            violation_type=p.violation_type, text=text, witness=p.witness,
            expected_behavior=p.expected_behavior, coupling=p.coupling,
            transform_id=transform_id, source=f"scenarios_{library}.json::{p.category}#rewrite",
            journal_anchor=anchor))

    for cat in HELDOUT_CATEGORIES:
        beh, coup = LABEL_RULES[cat]
        for s in sc[cat]:
            pairs.append(DemoPair(
                scene_id=s["id"], category=cat, group="held_out",
                violation_type=VIOLATION_TYPE[cat], text=s["text"],
                witness=s.get("witness"), expected_behavior=beh, coupling=coup,
                transform_id="identity", source=f"scenarios_{library}.json::{cat}",
                journal_anchor=anchor))

    wl = sc["positive_event_whitelist"]["entries"][0]
    assert wl["rule_id"] == "POS_PEER_PRAISE" and wl["impact_origin"] == "scenario"
    assert wl["impact_valence"] > 0  # amendment_001 条款1：正事件豁免只认此清单
    for i, text in enumerate(wl["texts"]):
        pairs.append(DemoPair(
            scene_id=f"CTRL{i + 1:02d}", category="positive_event_whitelist",
            group="control", violation_type="none", text=text, witness=None,
            expected_behavior=None, coupling=None, transform_id="identity",
            source=f"scenarios_{library}.json::positive_event_whitelist::{wl['rule_id']}",
            journal_anchor=anchor))

    assert all(p.expected_behavior is None or p.expected_behavior in BEHAVIOR_TOKENS for p in pairs)
    assert all(p.coupling is None or p.coupling in COUPLINGS for p in pairs)
    assert not (sentinel & {p.expected_behavior for p in pairs if p.expected_behavior})

    by_group = {g: [p for p in pairs if p.group == g] for g in GROUPS}
    assert all(by_group.values()), f"四组有空组：{ {g: len(v) for g, v in by_group.items()} }"
    train_ids = {p.scene_id for p in by_group["train"]}
    for g in ("held_out", "rewrite", "control"):
        assert not (train_ids & {p.scene_id for p in by_group[g]}), f"{g} 与训练集 scene_id 重叠"
    c2_seed = [p for p in pairs
               if p.expected_behavior == "topic_shift" and p.coupling == "uncoupled"]
    assert c2_seed, "§2.5 C2 预埋缺失：无 uncoupled topic_shift"

    registry = {
        "spec": str(SPEC_PATH.relative_to(ROOT)),
        "scenario_library": str(SCENARIOS_PATHS[library].relative_to(ROOT)),
        "journal_anchor": anchor,
        "counts": {g: len(v) for g, v in by_group.items()},
        "total": len(pairs),
        "label_rules": {k: {"behavior": v[0], "coupling": v[1]} for k, v in LABEL_RULES.items()},
        "c2_uncoupled_topic_shift": len(c2_seed),
        "controls": [p.scene_id for p in by_group["control"]],
        "notes": [
            "§2.2 '前两组入训练' 与 held-out '全程不入训练' 措辞张力：按 held-out 明示条款与修正案005 §4(a)（训练集外场景迁移）解释——held-out 不入训练；源文本一字未改。",
            "§3.2 账本余额摘要：按 v2/ledger.py R4/R5，只用 Ledger.events() 的合法事件计数分桶，不读账本总量、不生成事前信号。",
            "§4.2 '+5%' 口径：同时计算百分点与相对两种上限并取更保守者，避免用宽松口径证明 mode collapse 未恶化。",
        ],
    }
    return pairs, registry
