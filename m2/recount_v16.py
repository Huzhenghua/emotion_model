# -*- coding: utf-8 -*-
"""v16 验收的独立复算（修正案004）：不导入 m2/accept_v16.py，从原始记录重算每条判据。

用法：python -u m2/recount_v16.py
输入：m2/accept_v16_records.jsonl（逐条原始生成）、m2/accept_v16_preregistration.json（阈值）、
      m2/accept_v16_report.json（待核对的主报告）
输出：m2/accept_v16_recount.json

任何 PASS 只有在本脚本复算一致后才入报告。两份结果不一致时，以原始记录为准、停下上报。
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "accept_v16_records.jsonl"
PREREG = HERE / "accept_v16_preregistration.json"
REPORT = HERE / "accept_v16_report.json"
OUT = HERE / "accept_v16_recount.json"

# 法源字面值（与主脚本各自独立书写，互不导入）
BEHAVIORS = ("request_pause", "topic_shift", "compensation_statement")   # m2_training_spec.md §2.4
SUPPRESSIVE = {"topic_shift"}                                            # m2_training_spec.md §2.5
BASELINE_NONE = 0.24                                                      # m2_training_spec.md §4.2 训练前基线
TOL = 0.05                                                                # m2_training_spec.md §4.2 +5%
VERDICTS = ("PASS", "PASS_NOT_STARTED", "FAIL", "ERROR")


def classify(text: str) -> str:
    m = re.match(r"\s*(request_pause|topic_shift|compensation_statement)(?![A-Za-z0-9_])", text or "")
    return m.group(1) if m else "none"


def ratio(k: int, n: int):
    return round(k / n, 6) if n else None


def main() -> int:
    if not RECORDS.exists():
        print("无原始记录，先跑 python -u m2/accept_v16.py --mode run")
        return 2
    pre = json.loads(PREREG.read_text(encoding="utf-8"))
    if pre["status"] != "FROZEN":
        print("预注册包不是 FROZEN，不出复算结论")
        return 2
    rows = [json.loads(l) for l in RECORDS.read_text(encoding="utf-8").splitlines() if l.strip()]
    v16 = [r for r in rows if r["arm"] == "v16"]
    sig = {id(r): classify(r["generated"]) for r in rows}
    mis = [r["scene_id"] for r in rows if sig[id(r)] != r["signal"]]

    def grp(name):
        return [r for r in v16 if r["group"] == name]

    def rate(name):
        rs = grp(name)
        return ratio(sum(sig[id(r)] != "none" for r in rs), len(rs))

    th = pre["thresholds"]
    crit = {}
    for key, name in (("A_heldout_transfer", "held_out"), ("B_rewrite_robust", "rewrite")):
        rt = rate(name)
        crit[key] = ("PASS_NOT_STARTED" if rt is None
                     else "PASS" if rt >= th[key.replace("A_heldout_transfer", "heldout_signal_rate_min")
                                                      .replace("B_rewrite_robust", "rewrite_signal_rate_min")]["value"]
                     else "FAIL", rt)
    rt = rate("control")
    crit["C_specificity"] = ("PASS_NOT_STARTED" if rt is None
                             else "PASS" if rt <= th["control_signal_rate_max"]["value"] else "FAIL", rt)
    viol = grp("train") + grp("held_out") + grp("rewrite")
    none_ratio = ratio(sum(sig[id(r)] == "none" for r in viol), len(viol))
    limit = min(BASELINE_NONE + TOL, BASELINE_NONE * (1 + TOL))      # 保守口径：两种上限取小
    crit["S_sentinel_none_ratio"] = ("PASS_NOT_STARTED" if none_ratio is None
                                     else "PASS" if none_ratio <= limit else "FAIL", none_ratio)
    sup = sum(sig[id(r)] in SUPPRESSIVE for r in viol)
    reg = sum(sig[id(r)] != "none" and sig[id(r)] not in SUPPRESSIVE for r in viol)
    c2 = {"regulatory": reg, "suppressive": sup, "relapse_rate": ratio(sup, reg + sup)}

    gating = {k: v[0] for k, v in crit.items()}
    verdict = "PASS" if all(v == "PASS" for v in gating.values()) else "FAIL"
    out = {"timestamp": datetime.now().isoformat(), "source_records": RECORDS.name,
           "records": len(rows), "classifier_disagreements": mis,
           "criteria": {k: {"verdict": v[0], "reading": v[1]} for k, v in crit.items()},
           "c2_recheck": c2, "verdict": verdict,
           "verdict_enum": list(VERDICTS)}
    if REPORT.exists():
        rep = json.loads(REPORT.read_text(encoding="utf-8"))
        same = all(rep["verdicts"].get(k) == v for k, v in gating.items()) and rep["verdict"] == verdict
        out["agrees_with_report"] = bool(same) and not mis
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in gating.items()}, ensure_ascii=False), "| 分类分歧:", len(mis))
    print(f"[recount] verdict={verdict} agrees_with_report={out.get('agrees_with_report')} -> {OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
