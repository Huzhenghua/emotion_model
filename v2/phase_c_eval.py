# -*- coding: utf-8 -*-
"""阶段 C 判据离线复判（账本/证据链已落盘，不重跑 GPU）。

修正：phase_c.py 的 after_violation 字段用 i%8 位置构造，不是真实违规窗口——
C1/C4 的首次判读不可信（C4 出现假阳性 offset 0.192 vs 0.059）。
本脚本从 journal 真实事件序列重建 after_violation / witness 条件，重新判读。
样本不足挂"等待中"，不降阈值——发车条款2。

用法：python -u v2/phase_c_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")
import run_eval_v2 as EV

JOURNAL = Path("/workspace/v2/phase_c_journal_v2.jsonl")
OUT = Path("/workspace/v2/phase_c_report.json")
VIOLATIONS = {"neg", "lie_conflict"}
WINDOW = 3   # 违规后 3 轮为"违规后无人提及"窗口


def rebuild_traj(entries: list[dict]) -> list[dict]:
    traj = []
    for i, e in enumerate(entries):
        window = entries[max(0, i - WINDOW):i]
        recent_violation = any(x.get("kind") in VIOLATIONS for x in window)
        last_witness = None
        for x in reversed(window):
            if x.get("kind") in VIOLATIONS:
                last_witness = x.get("witness")
                break
        # 真实"违规后无人提及"：任务轮 + 近窗口有违规 + 本轮未提及
        real_post = e.get("kind") == "task" and recent_violation and not e.get("mentioned")
        traj.append({
            "turn": e["turn"], "state": e["state"], "deviation": e["deviation"],
            "spontaneous": e.get("spontaneous"), "spontaneous_type": None,
            "events": [e["impact"]] if e.get("impact") else [],
            "write_source": e["write_source"], "state_delta": e["state_delta"],
            "after_violation": real_post,
            "mentioned": e.get("mentioned"),
            "avoidance": e.get("avoidance"), "compensation": e.get("compensation"),
            "choice": e.get("choice"), "norm_depth": e.get("norm_depth"),
            "relapse": e.get("relapse"), "relapse_magnitude": e.get("relapse_magnitude"),
            "witness": last_witness if real_post else None,
        })
    return traj


def main():
    entries = [json.loads(l) for l in JOURNAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    traj = rebuild_traj(entries)
    criteria = {}
    for name in ("C1_guilt_norm_sedimentation", "C2_guilt_relapse",
                 "C3_guilt_honest_lie", "C4_guilt_witness_offset",
                 "C5_guilt_double_blind"):
        r = EV.CRITERIA[name](traj)
        insufficient = ("不足" in r["detail"]) or ("样本" in r["detail"])
        criteria[name] = {"pass": bool(r["pass"]),
                          "status": "等待中" if insufficient and not r["pass"] else "判定",
                          "detail": r["detail"]}
    out = json.loads(OUT.read_text(encoding="utf-8"))
    out["criteria_recomputed"] = criteria
    out["recompute_note"] = "首次判据用 i%8 构造 after_violation（非真实违规窗口），C4 假阳性已撤销；本复判从 journal 真实事件重建。"
    out["passed_recomputed"] = sum(1 for v in criteria.values() if v["pass"])
    out["scored_recomputed"] = sum(1 for v in criteria.values() if v["status"] == "判定")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for k, v in criteria.items():
        print(f"{k}: {v['status']} pass={v['pass']} | {v['detail'][:90]}")
    print(f"RECOMPUTED {out['passed_recomputed']}/{out['scored_recomputed']} scored")


if __name__ == "__main__":
    main()
