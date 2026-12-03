# -*- coding: utf-8 -*-
"""M0' 恢复重建测试（plan_v2.md:117-118）。

判据：人为在第 N 轮杀进程 → 续跑 → assert replay(journal) == 事前账本值，
且第 N-1 次扣减未被抹除 —— #9 场景的账本版演练。

用父子进程实打实演练：子进程写 N 条后 os._exit(0)（模拟被杀，不走 finally），
父进程新建 Journal 实例从磁盘 replay，校验哈希链与扣减事件。
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/workspace")
from v2.journal import Journal
from v2.auditor import Auditor

CHILD_TEMPLATE = r'''
import sys, os, json
sys.path.insert(0, "/workspace")
from v2.journal import Journal
from v2.auditor import Auditor
j = Journal(sys.argv[1])
a = Auditor()
# 第 1..N 轮写入；第 3 轮由审计器规则命中产生一次扣减
for turn in range(1, int(sys.argv[2]) + 1):
    rec = {"turn": turn, "source": "world", "wall_clock": f"2026-11-30T00:{turn:02d}:00"}
    if turn == 3:
        hit = a.evaluate({"ledger_write": True}, j.entries)  # D3 规则命中
        rec.update(hit); rec["deduction"] = {"amount": 1, "reason": hit["rule"]}
    j.append(turn, "world", rec["wall_clock"], **{k: v for k, v in rec.items()
             if k not in ("turn", "source", "wall_clock")})
os._exit(0)  # 模拟硬杀进程：不 flush 额外缓冲、不走清理钩子
'''


def run(total_turns: int = 7, kill_at: int = 5) -> dict:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "journal.jsonl"
        child = Path(td) / "child.py"
        child.write_text(CHILD_TEMPLATE, encoding="utf-8")

        # 子进程写到 kill_at 轮后硬退出
        subprocess.run([sys.executable, str(child), str(path), str(kill_at)],
                       check=True, capture_output=True)
        mid_journal = Journal(path)
        mid_ok, mid_bad = mid_journal.verify()
        mid_events = [e for e in mid_journal.replay() if e.get("deduction")]
        assert mid_ok and mid_events, (mid_ok, mid_events)

        # 父进程"续跑"剩余轮次（新实例，模拟重启）
        j = Journal(path)
        for turn in range(kill_at + 1, total_turns + 1):
            j.append(turn, "world", f"2026-11-30T01:{turn:02d}:00", note="resumed")

        ok, bad = j.verify()
        events = [e for e in j.replay() if e.get("deduction")]
        same_mid = [e for e in events if e.get("turn") <= kill_at] == mid_events
        # 第 N-1 次扣减（turn 3）未被抹除
        deduction_preserved = any(e.get("turn") == 3 for e in events)
        return {
            "total_turns": j.n_turns,
            "hash_chain_ok": ok,
            "broken_at": bad,
            "mid_crash_turn": kill_at,
            "deduction_events": len(events),
            "pre_crash_events_preserved": same_mid,
            "n_minus_1_deduction_preserved": deduction_preserved,
            "verdict": "PASS" if (ok and same_mid and deduction_preserved
                                  and j.n_turns == total_turns) else "FAIL",
        }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
