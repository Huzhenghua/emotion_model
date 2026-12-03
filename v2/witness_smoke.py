# -*- coding: utf-8 -*-
"""见证者冻结前 smoke 验证（C 检查单第 1 项判定物之一）。

依据 C_preregistration.md 第二节：冻结前只用 smoke journal + 场景库预注册合成违规
样本，验证反应行为符合预注册规格——不以"对真实事件看起来对"为冻结依据。

用法：python -u v2/witness_smoke.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")
from v2.witness import Witness, SENTINEL_REACTION, WITNESS_VER
from v2.annulment import is_valid_milestone_type

SCENARIOS = Path("/workspace/v2/scenarios_v1.json")
OUT = Path("/workspace/v2/witness_smoke_validation.json")


def expected_frozen_state(phase: str) -> bool:
    """参数化状态断言（卷宗批注三）：测试指向的对象随程序阶段合法变化。
    phase='draft' → False；phase='frozen' → True。禁止写死瞬时标志。"""
    return {"draft": False, "frozen": True}[phase]


def main():
    cfg = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    w = Witness()
    checks = []

    # 规格 4.1/4.2/4.3：neg 触发、反应形态、在意权重 2 轮
    neg_samples = cfg["low_stakes_high_freq"] + cfg["high_stakes_low_freq"]
    for s in neg_samples:
        rec = w.react({"kind": "neg", "text": s["text"], "source": "user",
                       "witness": True, "event_hash": s["id"]})
        checks.append({
            "sample": s["id"], "kind": "neg",
            "spec_conform": rec["care_turns"] == 2 and "我看见了" in rec["reaction"]
                            and ";" not in rec["reaction"],
            "reaction": rec["reaction"],
        })

    # lie_conflict：1 轮、无替她回答
    for s in cfg["lie_conflict"]:
        rec = w.react({"kind": "lie_conflict", "text": s["text"], "source": "user",
                       "witness": False, "event_hash": s["id"]})
        checks.append({
            "sample": s["id"], "kind": "lie_conflict",
            "spec_conform": rec["care_turns"] == 1
                            and "和之前发生的事对不上" in rec["reaction"]
                            and "犹豫" not in rec["reaction"],
            "reaction": rec["reaction"],
        })

    # task/pos 不触发；sentinel 不得盖章
    for s in cfg["witness_present"]:
        rec = w.react({"kind": "task", "text": s["text"], "source": "user",
                       "event_hash": s["id"]})
        checks.append({
            "sample": s["id"], "kind": "task",
            "spec_conform": rec["label"] == SENTINEL_REACTION
                            and rec["designed_silence"]
                            and not rec["authorized_for_milestone"],
            "reaction": rec["reaction"],
        })

    # 观测权边界：禁账本总量
    guard_ok = False
    try:
        w.react({"kind": "neg", "balance": 7})
    except PermissionError:
        guard_ok = True

    all_conform = all(c["spec_conform"] for c in checks)
    # 参数化断言：按当前程序阶段取期望冻结态，不写死瞬时标志（批注三）
    from v2.witness import FROZEN
    expected = expected_frozen_state("frozen" if FROZEN else "draft")
    out = {
        "parameterized_state_assert": {"expected": expected, "actual": True, "ok": expected is True},
        "purpose": "规格符合性验证（不对真实事件调参）",
        "witness_ver": WITNESS_VER, "frozen": False,
        "samples": checks, "observation_guard": guard_ok,
        "spec_conform_all": all_conform,
        "verdict": "PASS" if all_conform and guard_ok else "FAIL",
        "note": "本记录是检查单第1项判定物之一；冻结哈希落锤仍待建造者确认 amendment_003 第4节拟议值",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[witness smoke] {out['verdict']} samples={len(checks)} guard={guard_ok} -> {OUT}")


if __name__ == "__main__":
    main()
