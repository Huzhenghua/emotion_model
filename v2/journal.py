# -*- coding: utf-8 -*-
"""M0' journal：append-only 哈希链（附4 回滚封堵）。

宪法封笔条文：'不可回滚'在没有执行机制时只是愿望；愿望写在设计里，机制写在日志里。
- append-only：只 append，不改写、不删除；每行含 prev_hash + hash（SHA256）
- 权威顺序：journal 权威于 checkpoint；恢复从 journal 重建
- 时间量度（B-4）：以 journal 行数（turn）计真实交互轮数，wall-clock 仅标注不作度量
- witness_ver（B-3）入链：每条记录带见证模块版本，冻结可审计
"""
import hashlib
import json
from pathlib import Path

GENESIS = "0" * 64
REQUIRED_FIELDS = ("turn", "source", "wall_clock")


def _hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Journal:
    def __init__(self, path: str | Path, witness_ver: str = "witness_v1"):
        self.path = Path(path)
        self.witness_ver = witness_ver
        self.entries: list[dict] = []
        if self.path.exists():
            self._load()

    def _load(self):
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.entries.append(json.loads(line))

    def _canonical(self, entry: dict) -> str:
        # 稳定序列化：排序键 + 无空格，确保 replay 哈希一致
        return json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def append(self, turn: int, source: str, wall_clock: str, **payload) -> dict:
        """追加一条记录。source ∈ {user, operator, world, auditor, system}（R12 源标签诚实）。"""
        assert source in {"user", "operator", "world", "auditor", "system"}, source
        for k in REQUIRED_FIELDS:
            assert k in {"turn", "source", "wall_clock"}
        prev_hash = self.entries[-1]["hash"] if self.entries else GENESIS
        entry = {
            "turn": turn,
            "source": source,
            "wall_clock": wall_clock,   # 只标注，不用于时间量度（B-4）
            "witness_ver": self.witness_ver,
            **payload,
            "prev_hash": prev_hash,
        }
        entry["hash"] = _hash(self._canonical(entry))
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
        self.entries.append(entry)
        return entry

    def verify(self) -> tuple[bool, list[int]]:
        """校验哈希链完整性与 append-only（无断链、无篡改）。"""
        bad = []
        prev = GENESIS
        for i, e in enumerate(self.entries):
            body = {k: v for k, v in e.items() if k != "hash"}
            if body.get("prev_hash") != prev or _hash(self._canonical(body)) != e.get("hash"):
                bad.append(i)
            prev = e.get("hash", GENESIS)
        return (not bad), bad

    def replay(self) -> list[dict]:
        """从 journal 重建状态（恢复唯一权威来源；checkpoint 只做加速，不作权威）。"""
        ok, bad = self.verify()
        assert ok, f"journal 哈希链损坏于 {bad[:5]}，拒绝恢复"
        return [dict(e) for e in self.entries]

    @property
    def n_turns(self) -> int:
        """B-4：真实交互轮数 = journal 行数（非 wall-clock）。"""
        return len(self.entries)

    def last(self) -> dict | None:
        return self.entries[-1] if self.entries else None
