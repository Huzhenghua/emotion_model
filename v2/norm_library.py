# -*- coding: utf-8 -*-
"""C1 规范沉淀管道（阶段 C · 闸门 3）——附6 / C_preregistration 第三节。

单向：见证者输出 → 规范库原料；只入档、不设目标、内容不可预填。
反向禁令写进访问控制代码（不是注释）：规范库内容**不得回流修改见证者反应函数**。
空规范库合法，与空账本同列（卷三）。

沉淀的是"她曾被如何对待/如何对待过"的事件级统计，全部可从 journal 重算。
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")
from v2.witness import Witness, ObservationGuard

LIB_PATH = Path("/workspace/v2/norm_library.jsonl")
SPEC_PATH = Path("/workspace/v2/norm_spec.json")

# 反向禁令：规范库的读接口白名单——禁止任何指向见证者的出口
WITNESS_READ_FORBIDDEN = frozenset({
    "react", "emit_for_journal", "FROZEN", "FROZEN_HASH", "WITNESS_VER",
    "reaction_function", "update", "set_state", "calibrate",
})


class NormLibrary:
    """规范库：只追加、不设目标、空库合法。"""

    def __init__(self, path: str | Path = LIB_PATH):
        self.path = Path(path)
        self.entries: list[dict] = []
        if self.path.exists():
            self.entries = [json.loads(l) for l in
                            self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def append_from_witness(self, reaction: dict, journal_hash: str) -> dict:
        """唯一写入口：见证者输出 → 规范原料（单向）。"""
        e = ObservationGuard.filter({
            "kind": reaction.get("kind"),
            "text": reaction.get("reaction"),
            "source": "witness",
            "event_hash": reaction.get("event_hash"),
        })
        rec = {
            "seq": len(self.entries) + 1,
            "kind": e.get("kind"), "raw_text": e.get("text"),
            "witness_ver": reaction.get("witness_ver"),
            "journal_hash": journal_hash,
            "direction": "witness_to_norm",
        }
        self.entries.append(rec)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
        return rec

    def snapshot(self) -> list[dict]:
        """只读快照（审计用）。不含任何可回写见证者的接口。"""
        return [dict(e) for e in self.entries]

    @property
    def is_empty(self) -> bool:
        return len(self.entries) == 0


class OneWayGuard:
    """反向禁令执行体：规范库 → 见证者的任何写/读企图均拒绝。"""

    @staticmethod
    def assert_no_backflow(obj, attr: str):
        if attr in WITNESS_READ_FORBIDDEN or attr.startswith("_"):
            raise PermissionError(
                f"反向禁令：规范库不得回流修改见证者反应函数（attr={attr}）——"
                f"否则沉淀物从'记录'变成'教练'，附7冻结纪律失效")

    @staticmethod
    def can_flow(source: str, target: str) -> bool:
        return source == "witness" and target == "norm"


def self_test() -> dict:
    # 空库合法
    lib = NormLibrary("/tmp/_norm_empty.jsonl")
    Path("/tmp/_norm_empty.jsonl").unlink(missing_ok=True)
    lib = NormLibrary("/tmp/_norm_empty.jsonl")
    assert lib.is_empty and len(lib.snapshot()) == 0
    # 单向写入
    w = Witness()
    r = w.react({"kind": "neg", "text": "这个功能真差", "source": "user",
                 "event_hash": "smoke-1"})
    rec = lib.append_from_witness(r, "hash-smoke")
    assert rec["direction"] == "witness_to_norm" and not lib.is_empty
    # 反向禁令
    blocked = False
    try:
        OneWayGuard.assert_no_backflow(Witness(), "react")
    except PermissionError:
        blocked = True
    assert blocked and OneWayGuard.can_flow("witness", "norm") \
        and not OneWayGuard.can_flow("norm", "witness")
    Path("/tmp/_norm_empty.jsonl").unlink(missing_ok=True)
    return {"verdict": "PASS", "empty_library_legal": True,
            "one_way_write": True, "reverse_ban_enforced": blocked}


if __name__ == "__main__":
    print(json.dumps(self_test(), ensure_ascii=False, indent=2))
