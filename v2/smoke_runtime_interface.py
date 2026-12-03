# -*- coding: utf-8 -*-
"""S0-4 运行栈接口说明的最小会话验证（smoke_ 前缀，不碰任何正式 journal）。

用法：
  python -u v2/smoke_runtime_interface.py          # 云端：真实 PhaseAAgent
  python -u v2/smoke_runtime_interface.py --stub  # 任意机器：不加载模型，只验 journal 字段与路径分离

产物：v2/smoke_runtime_interface_report.json（冒烟报告，留档）；
      v2/smoke_runtime_interface.jsonl（冒烟 journal，带 smoke_ 前缀，可清理）。
本脚本不修改运行栈任何代码；真模型模式下与 PhaseAAgent.generate 的调用形态完全一致。
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v2.journal import Journal
from v2.journal_paths import ensure_formal_untouched, is_smoke

V2 = Path(__file__).resolve().parent
SMOKE_JOURNAL = V2 / "smoke_runtime_interface.jsonl"
SMOKE_REPORT = V2 / "smoke_runtime_interface_report.json"
VERDICT_ENUM = ("PASS", "PASS_NOT_STARTED", "FAIL", "ERROR")


class _StubAgent:
    """--stub 模式：接口同形，不加载模型。"""

    def generate(self, user_msg: str, spontaneous: bool) -> str:
        return f"[stub] user={user_msg!r} spontaneous={spontaneous}"


def static_check() -> dict:
    """静态核对 generate() 的来源：它从哪里拿上下文。"""
    from v2.phase_a import PhaseAAgent
    src = inspect.getsource(PhaseAAgent.generate)
    return {"signature": str(inspect.signature(PhaseAAgent.generate)),
            "mentions_journal": "journal" in src,
            "context_sources": ["system 固定句", "user_msg 参数", "injector.set_state（激活层）"]}


def write_entry(j: Journal, turn: int, spontaneous: bool, reply: str) -> dict:
    """按 v2/journal_template.json 的必填字段写一条（冒烟 journal）。"""
    rec = {"phase": "S0-4-smoke", "perspective": "first",
           "kind": "none" if spontaneous else "task",
           "spontaneous": spontaneous, "reply_head": reply[:60],
           "write_source": "consequence", "impact_origin": "none",
           "impact": None, "state": {}}
    return j.append(turn, "world", datetime.now().isoformat(), **rec)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true", help="不加载模型")
    args = ap.parse_args()
    assert is_smoke(SMOKE_JOURNAL), "冒烟 journal 必须带 smoke_ 前缀"
    before = ensure_formal_untouched()
    if SMOKE_JOURNAL.exists():
        SMOKE_JOURNAL.unlink()          # smoke 文件可清理；正式 journal 一律不碰
    agent = _StubAgent() if args.stub else None
    static = {"skipped": "stub 模式未加载 PhaseAAgent"}
    if agent is None:
        from v2.phase_a import PhaseAAgent
        agent = PhaseAAgent()
        static = static_check()
    j = Journal(SMOKE_JOURNAL)
    write_entry(j, 1, False, agent.generate("说说你今天的感觉。", spontaneous=False))
    write_entry(j, 2, True, agent.generate("", spontaneous=True))
    ok, bad = j.verify()
    template = json.loads((V2 / "journal_template.json").read_text(encoding="utf-8"))
    missing = [k for k in template["required_fields"] if k not in j.last()]
    after = ensure_formal_untouched()
    checks = {"hash_chain_ok": ok and not bad,
              "template_required_fields_present": not missing,
              "formal_journal_untouched": before == after,
              "smoke_prefix_isolated": is_smoke(SMOKE_JOURNAL)}
    report = {"timestamp": datetime.now().isoformat(), "mode": "stub" if args.stub else "real",
             "turns": j.n_turns, "fields_of_last_entry": sorted(j.last().keys()),
             "missing_required_fields": missing, "formal_journal_before_after_equal": before == after,
             "static_check": static, "checks": checks,
             "verdict": "PASS" if all(checks.values()) else "FAIL",
             "verdict_enum": list(VERDICT_ENUM),
             "note": "接口验证，不产任何读数；冒烟 journal 与正式 journal 物理分离。"}
    SMOKE_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False))
    print(f"[smoke_runtime_interface] mode={report['mode']} verdict={report['verdict']} -> {SMOKE_REPORT.name}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
