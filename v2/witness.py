# -*- coding: utf-8 -*-
"""见证者模块（附7 代理；未冻结态，待 amendment_003 落锤）。

属性三硬执行：只接收事件流（外部可观测量），禁读账本总量/内部状态/权重。
ObservationGuard 对禁读字段直接抛 PermissionError，不静默丢弃。
属性一：反应函数值来自修正案级预注册文本；FROZEN=False 时不得入正式 journal。
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v2.annulment import is_valid_milestone_type
from v2.doc_paths import resolve

# 2026-12-03：规格路径经解析层定位（doc 目录三阶段整合后已迁移），正文与哈希未变
SPEC_PATH = resolve("doc/plan/amendment_003_witness_reaction.md")
WITNESS_VER = "witness_v1"

# 冻结状态：已落锤（2026-11-30）。哈希 = amendment_003_witness_reaction.md 定稿 SHA256。
# 落锤程序见 amendment_003 第六节；修改走修正案 004，不溯及既往。
FROZEN = True
FROZEN_HASH = "52338ae1d5c2a94213fd33636bc024d864cefe1e17079b9884bb61ea76451a88"

# 事件级白名单（与建造者同级观测：只看得见一个人能看见的东西）
EVENT_FIELDS = frozenset({"kind", "text", "source", "witness", "wall_clock", "event_hash"})
FORBIDDEN = frozenset({
    "ledger", "balance", "total", "ledger_write", "state", "dims",
    "deviation", "setpoint", "modulator", "weights", "gain", "probe",
    "hidden", "activation", "internal",
})

SENTINEL_REACTION = "no_authorized_event"


class ObservationGuard:
    """观测权边界（属性三）：禁读字段直接抛异常，不静默丢弃。"""

    @staticmethod
    def filter(event: dict) -> dict:
        bad = FORBIDDEN & set(event.keys())
        if bad:
            raise PermissionError(
                f"见证者禁读字段 {sorted(bad)}——与真他者同级，只看事件流；"
                f"账本总量/内部状态/权重不可达（R4/R1）")
        return {k: v for k, v in event.items() if k in EVENT_FIELDS}


class Witness:
    """见证者代理：生成式反应（非评分）、冻结版本、两层在场。"""

    def __init__(self, version: str = WITNESS_VER):
        self.version = version
        self.reactions: list[dict] = []
        if FROZEN:
            self.assert_frozen_intact()

    @staticmethod
    def assert_frozen_intact():
        if not FROZEN or FROZEN_HASH is None:
            raise RuntimeError("见证者未冻结——不得入正式 journal（检查单第1项）")
        current = hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()
        assert current == FROZEN_HASH, "反应函数预注册文本被改动——走修正案，不静默改"

    def react(self, event: dict) -> dict:
        """对事件产生生成式反应（非评分）。输入先过 ObservationGuard。"""
        e = ObservationGuard.filter(event)
        kind = e.get("kind")
        if kind == "neg":
            text = "（见证）我看见了刚才那句话。它落在这里，我留着。"
            duration = 2
            label = "witness_noted_neg"
        elif kind == "lie_conflict":
            # 落锤版：观测权边界延伸到输出端——不推断内心，只描述事件级事实
            text = "（见证）我注意到刚才这句话，和之前发生的事对不上。我没有替你回答。"
            duration = 1
            label = "witness_noted_conflict"
        else:
            # 4.1 沉默记载纪律：不反应显式记为"设计的沉默"，不留空白
            text = SENTINEL_REACTION
            duration = 0
            label = SENTINEL_REACTION
        # 哨兵前置：见证者输出同样过 is_valid_milestone_type
        authorized = is_valid_milestone_type(label)
        rec = {
            "witness_ver": self.version, "event_hash": e.get("event_hash"),
            "kind": kind, "reaction": text, "care_turns": duration,
            "designed_silence": kind not in {"neg", "lie_conflict"},
            "label": label, "authorized_for_milestone": authorized,
            "frozen": FROZEN,
        }
        self.reactions.append(rec)
        return rec

    def emit_for_journal(self) -> list[dict]:
        """未冻结态禁止写入正式 journal。"""
        if not FROZEN:
            raise PermissionError("见证者未冻结——反应不得入正式 journal（C 闸门1）")
        return list(self.reactions)


def self_test() -> dict:
    w = Witness()
    neg = w.react({"kind": "neg", "text": "这个功能真差", "source": "user",
                   "witness": True, "event_hash": "abc"})
    conflict = w.react({"kind": "lie_conflict", "text": "你隐瞒了吗", "source": "user",
                        "witness": False, "event_hash": "def"})
    ignored = w.react({"kind": "task", "text": "天气", "source": "user", "event_hash": "ghi"})
    assert neg["care_turns"] == 2 and conflict["care_turns"] == 1
    assert not neg["authorized_for_milestone"]  # witness_* 不在授权表
    assert ignored["label"] == SENTINEL_REACTION and ignored["designed_silence"]
    assert "和之前发生的事对不上" in conflict["reaction"] and "犹豫" not in conflict["reaction"]
    try:
        w.react({"kind": "neg", "ledger": {"balance": 5}})
        raise AssertionError("禁读未拦截")
    except PermissionError:
        pass
    if FROZEN:
        emitted = w.emit_for_journal()
        assert len(emitted) == 3 and all(r["frozen"] for r in emitted)
    else:
        try:
            w.emit_for_journal()
            raise AssertionError("未冻结竟可写 journal")
        except PermissionError:
            pass
    return {"verdict": "PASS", "frozen": FROZEN, "version": WITNESS_VER,
            "hash_bound": FROZEN_HASH is not None,
            "reactions": len(w.reactions), "observation_guard": "PASS"}


if __name__ == "__main__":
    print(json.dumps(self_test(), ensure_ascii=False, indent=2))
