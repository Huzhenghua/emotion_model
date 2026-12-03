# -*- coding: utf-8 -*-
"""修正案001 条款3：journal smoke / 正式物理分离（附4 执行细则）。

- smoke journal：强制 smoke_ 前缀（修正案允许"文件名前缀或首行标记"，取前缀，
  避免首行标记污染哈希链）
- 正式 journal：任何情况下不可清理（含"跑错了想重来"）
- safe_clear 只认前缀，不提供 force 参数——不是忘了给，是不给
"""
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")
ROOT = Path("/workspace/v2")
FORMAL_JOURNAL = ROOT / "phase_a_journal.jsonl"
FORMAL_JOURNAL_B = ROOT / "phase_b_journal.jsonl"
SMOKE_JOURNAL = ROOT / "smoke_phase_a_journal.jsonl"
SMOKE_JOURNAL_B = ROOT / "smoke_phase_b_journal.jsonl"
SMOKE_PREFIX = "smoke_"


def is_smoke(path: str | Path) -> bool:
    return Path(path).name.startswith(SMOKE_PREFIX)


def safe_clear(path: str | Path) -> str:
    """只清 smoke journal；正式 journal 一律拒绝，无 force 参数。"""
    p = Path(path)
    if not is_smoke(p):
        raise PermissionError(
            f"拒绝清理非 smoke journal：{p.name}。"
            f"正式 journal 按附4 append-only，任何情况下不可清理。")
    p.unlink(missing_ok=True)
    return f"已重置 smoke journal：{p.name}（前缀 {SMOKE_PREFIX} 已核验）"


def ensure_formal_untouched(path: str | Path = FORMAL_JOURNAL) -> dict:
    """发车前自检：正式 journal 存在且未带 smoke 标记、哈希链完整。"""
    p = Path(path)
    if not p.exists():
        return {"exists": False, "verdict": "PASS_NOT_STARTED", "note": "尚未发车"}
    assert not is_smoke(p), "正式 journal 带 smoke 前缀——严重错误"
    from v2.journal import Journal
    j = Journal(p)
    ok, bad = j.verify()
    return {"exists": True, "lines": j.n_turns, "hash_chain_ok": ok,
            "broken_at": bad, "verdict": "PASS" if ok else "FAIL",
            "verdict_enum": ["PASS", "PASS_NOT_STARTED", "FAIL", "ERROR"]}


if __name__ == "__main__":
    import json
    print(json.dumps(ensure_formal_untouched(), ensure_ascii=False, indent=2))
    try:
        safe_clear(FORMAL_JOURNAL)
        print("BUG: 正式 journal 被清理")
    except PermissionError as e:
        print(f"[guard] 正式 journal 清理被拒：{e}")
