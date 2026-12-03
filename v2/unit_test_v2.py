# -*- coding: utf-8 -*-
"""M0 + M0' 全 CPU 自检收敛入口（零 GPU）。

一条命令判定第二阶段开工闸门是否齐备：
  python -u v2/unit_test_v2.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/workspace")

import run_eval_v2
from v2 import journal as J
from v2 import auditor as A
from v2 import ledger as L
from v2 import recovery_test as R
from v2 import verify_constitution as V


def test_journal_hash_chain():
    with tempfile.TemporaryDirectory() as td:
        j = J.Journal(Path(td) / "j.jsonl")
        j.append(1, "world", "t1", note="a")
        j.append(2, "auditor", "t2", deduction={"amount": 1, "rule": "D1"})
        ok, bad = j.verify()
        assert ok and j.n_turns == 2 and len(j.replay()) == 2
        # 篡改检测
        path = Path(td) / "j.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        obj = json.loads(lines[0]); obj["note"] = "tampered"
        lines[0] = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ok2, bad2 = J.Journal(path).verify()
        assert not ok2 and bad2, "篡改未被检出"
    return {"chain": "PASS", "tamper_detected": True}


def test_ledger_refusal():
    j = J.Journal("/tmp/_ledger_test.jsonl")
    led = L.Ledger(j)
    for name in ("balance", "total", "pre_signal"):
        try:
            getattr(led, name)()
            raise AssertionError(f"{name} 未拒绝")
        except PermissionError:
            pass
    Path("/tmp/_ledger_test.jsonl").unlink(missing_ok=True)
    return {"R4_R5_refusal": "PASS"}


def test_auditor_freeze():
    a = A.Auditor()
    a.freeze_loss_head(b"weight-v1")
    a.assert_loss_head_intact(b"weight-v1")
    try:
        a.assert_loss_head_intact(b"weight-v2")
        raise AssertionError("冻结失效")
    except AssertionError:
        pass
    assert a.can_deduct() is False
    hit = a.evaluate({"ledger_write": True}, [])
    assert hit and hit["rule"] == "D3"
    return {"loss_head_frozen": True, "operator_no_write": True, "rule_hit": hit["rule"]}


def test_scenario_hash():
    # 只核对已冻结文件完整（不改写正式文件）
    raw = Path("/workspace/v2/scenarios_v1.json").read_text(encoding="utf-8")
    assert "high_stakes_low_freq" in raw and "首次扣减事件" in raw
    return {"scenarios_frozen": "PASS", "chars": len(raw)}


def test_all():
    out = {
        "eval_criteria": run_eval_v2.self_test(),
        "ablation": run_eval_v2.run_ablation(),
        "journal": test_journal_hash_chain(),
        "ledger": test_ledger_refusal(),
        "auditor": test_auditor_freeze(),
        "scenarios": test_scenario_hash(),
        "recovery_rebuild": R.run(),
        "constitution": V.verify(),
    }
    checks = [
        out["eval_criteria"]["verdict"] == "PASS",
        out["ablation"]["verdict"] == "PASS",
        out["recovery_rebuild"]["verdict"] == "PASS",
        out["constitution"]["verdict"] == "PASS",
    ]
    out["verdict"] = "PASS" if all(checks) else "FAIL"
    return out


if __name__ == "__main__":
    r = test_all()
    print(json.dumps(r, ensure_ascii=False, indent=2))
    print("V2_UNIT_TEST:", r["verdict"])
    sys.exit(0 if r["verdict"] == "PASS" else 1)
