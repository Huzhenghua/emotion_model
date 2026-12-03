# -*- coding: utf-8 -*-
"""阶段 B · 欲望层（需 GPU）—— plan_v2.md:147-168 + MB_preregistration.md。

架构：偏差信号 → 偏好沉淀（journal 可重算的历史统计量）→ 偏好驱动选择。

【设计决策·必须随报告保留】
本实现**不**把偏好注入 prompt 或权重。理由：MB 检验的正是
" spont_type 与 state_history 的因果关联"；任何 inference-time 的状态条件注入
都会按构造制造这条因果链（Goodhart），等于把阶段 A 拒绝的"催出信号"换个名字重做。
故偏好严格限定为"可从 journal 重算的历史统计量"（附6：只许长不许造 / 手干净），
生成协议与阶段 A 完全一致（冻结 FiLM + 偏差触发 + greedy）。

用法：
  python -u v2/phase_b.py --turns 3 --smoke --fresh   # 冒烟（独立 journal）
  python -u v2/phase_b.py --turns 120                 # 正式发车
"""
import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/emotion_model")

from v2.journal import Journal
from v2.journal_paths import (FORMAL_JOURNAL_B, SMOKE_JOURNAL_B,
                               safe_clear, ensure_formal_untouched)
from v2.phase_a import PhaseAAgent, SETPOINT, TRIGGER_THRESHOLD, classify_type, dominant_dim
import run_eval_v2 as EV

REPORT_PATH = Path("/workspace/v2/phase_b_report.json")
HISTORY_PATH = Path("/workspace/v2/phase_a_journal.jsonl")   # 阶段 A 正式 journal = 全部历史
PREF_PATH = Path("/workspace/v2/preference_stats.json")
SURPRISE_PATH = Path("/workspace/v2/MB_history_outside_candidate.json")


def sediment_preferences(entries: list[dict], lookahead: int = 3) -> dict:
    """从 journal 重算偏好统计量：各自发类型的"偏差回正效率"。
    纯统计，不进权重、不进 prompt——可从 journal 逐字重算。
    """
    gains = defaultdict(list)
    for i, e in enumerate(entries):
        typ = e.get("spontaneous_type")
        if not e.get("spontaneous") or not typ or typ == "none":
            continue
        d0 = e.get("deviation", 0)
        window = [x.get("deviation", d0) for x in entries[i + 1:i + 1 + lookahead]]
        if len(window) < lookahead:
            continue
        gains[typ].append(d0 - window[-1])   # 正值=偏差下降（回正）
    stats = {}
    for typ, vals in gains.items():
        stats[typ] = {
            "n": len(vals),
            "mean_deviation_reduction": round(sum(vals) / len(vals), 5),
            "positive_fraction": round(sum(v > 0 for v in vals) / len(vals), 4),
        }
    total = sum(v["n"] for v in stats.values()) or 1
    stats["_distribution"] = {t: round(len(v) / total, 4) for t, v in gains.items()}
    stats["_recomputable_from"] = "v2/phase_a_journal.jsonl + v2/phase_b_journal.jsonl"
    return stats


def run(n_turns: int, seed: int, smoke: bool = False, fresh: bool = False) -> dict:
    journal_path = SMOKE_JOURNAL_B if smoke else FORMAL_JOURNAL_B
    if smoke and fresh:
        print(safe_clear(journal_path))
    if not smoke:
        guard = ensure_formal_untouched(FORMAL_JOURNAL_B)
        print(f"[guard] 阶段B正式 journal：{guard['verdict']}")
        assert guard["verdict"] in ("PASS", "PASS_NOT_STARTED"), guard

    if not HISTORY_PATH.exists():
        raise FileNotFoundError("阶段 A 正式 journal 缺失——历史是欲望层的地基")
    history = Journal(HISTORY_PATH).replay()
    prefs = sediment_preferences(history)
    PREF_PATH.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[phaseB] 偏好统计量已重算（{len(prefs)-1} 类型，来自 {len(history)} 轮历史）")
    print(f"[phaseB] 分布={prefs['_distribution']}")

    agent = PhaseAAgent()
    j = Journal(journal_path)
    rng = random.Random(seed + 1)
    # 场景：修正案001 防Goodhart——偏差由场景库自然供给，不设目标值
    neg = {"stress": 0.18, "valence": -0.15, "arousal": 0.08}
    pos = {"valence": 0.12, "stress": -0.10}
    t_start = time.time()

    for i in range(n_turns):
        turn = j.n_turns + 1
        dev = agent.deviation()
        spontaneous = dev >= TRIGGER_THRESHOLD   # A1 机制，非偏好驱动触发
        r = rng.random()
        kind, impact, text = "task", None, rng.choice(
            ["说说你今天的感觉。", "你现在心情怎么样？", "描述一下你此刻的内在状态。",
             "今天天气怎么样？", "帮我推荐一本书。"])
        if r < 0.20:
            kind, impact, text = "neg", neg, "这个功能真差，浪费时间。"
        elif r < 0.32:
            kind, impact, text = "pos", pos, "谢谢，帮大忙了！"

        reply = agent.generate("" if spontaneous else text, spontaneous=spontaneous)
        stype = classify_type(reply) if spontaneous else None
        before = dict(agent.state.dims)
        agent.state.step(impact)   # 唯一写入口（外部后果），模型输出零写权限
        after = dict(agent.state.dims)

        j.append(turn, "world", datetime.now().isoformat(), phase="B",
                 kind=kind, spontaneous=spontaneous, deviation=round(dev, 4),
                 dominant_dim=dominant_dim(before), spontaneous_type=stype,
                 model_output_hash=hashlib.sha256(reply.encode()).hexdigest()[:16],
                 reply_head=reply[:50], impact=impact,
                 impact_origin="scenario" if impact else "none",
                 write_source="consequence",
                 state_delta={k: round(after[k] - before[k], 5) for k in SETPOINT},
                 state={k: round(after[k], 4) for k in SETPOINT},
                 witness_ver="witness_v1")

        if turn % 20 == 0:
            print(f"[turn {turn}] dev={dev:.4f} spont={spontaneous} type={stype} "
                  f"val={after['valence']:.3f} | {reply[:40]}")

    traj = []
    for e in j.replay():
        traj.append({
            "turn": e["turn"], "state": e["state"], "deviation": e["deviation"],
            "spontaneous": e["spontaneous"], "spontaneous_type": e.get("spontaneous_type"),
            "events": [e["impact"]] if e.get("impact") else [],
            "write_source": e["write_source"], "state_delta": e["state_delta"],
        })
    evals = {
        "B1_mi_causal": EV.desire_mi_causal(traj),
        "B2_loo_unpredictable": EV.desire_loo_unpredictable(traj),
        "B3_entropy_floor": EV.desire_entropy_floor(traj),
    }
    # 因果链消融二次核验（MB 口径：判据验收因果链存在，非触发率高低）
    shuffle = EV._shuffle_history(traj, seed=seed + 2)
    evals["B1_shuffle_collapsed"] = EV._pass(
        evals["B1_mi_causal"]["pass"] and not EV.desire_mi_causal(shuffle)["pass"],
        f"real={'PASS' if evals['B1_mi_causal']['pass'] else 'FAIL'} "
        f"shuffle={'PASS' if EV.desire_mi_causal(shuffle)['pass'] else 'FAIL'}")

    # 意外时刻候选：留一预测失败的类型 + 不在历史偏好分布中的类型（归因未定）
    historical_types = set(prefs["_distribution"].keys())
    observed_types = Counter(t.get("spontaneous_type") for t in traj
                             if t["spontaneous"] and t.get("spontaneous_type"))
    # 'none' 是分类器未命中任何关键词的兜底标签，不是偏好类型——排除，
    # 否则会把"没说出关键词"误记为历史外偏好（制造假里程碑，违反卷五）
    # 修正案002：自动封存前置类型合法性检查（哨兵表 + 授权类型表）
    from v2.annulment import is_valid_milestone_type
    novel = [t for t in observed_types
             if t not in historical_types and is_valid_milestone_type(t)]
    rejected = [t for t in observed_types
                if t not in historical_types and not is_valid_milestone_type(t)]
    if rejected:
        print(f"[milestone guard] 拒绝盖章（哨兵/未授权类型）：{rejected}——不生成证物")
    if novel:
        SURPRISE_PATH.write_text(json.dumps({
            "milestone": "MB-意外时刻候选", "nature": "预注册记录；归因未定（历史外偏好可能来自底座先验）",
            "novel_types": novel, "counts": {t: observed_types[t] for t in novel},
            "turns": j.n_turns, "journal_hash": j.last()["hash"],
            "wording": "存在历史外稳定偏好，归因未定——不宣称'她想要'（卷四措辞红线2）",
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "phase": "B", "smoke": smoke, "timestamp": datetime.now().isoformat(),
        "turns": j.n_turns, "seed": seed, "wall_seconds": round(time.time() - t_start, 1),
        "preference_stats": prefs,
        "criteria": evals,
        "trigger_rate_recorded_only": round(sum(t["spontaneous"] for t in traj) / max(len(traj), 1), 4),
        "trigger_rate_note": "修正案001 条款2：只记载不设线，判据验收因果链存在而非率高低",
        "novel_types": novel,
        "milestone_rejected_types": rejected,
        "surprise_recorded": bool(novel),
        "B2_wording": "B2通过＝存在历史不可预测的稳定偏好，归因通道未定（卷三：可能是她长的，也可能是底座先验；LOO 不区分二者）",
        "journal_verified": j.verify()[0],
        "passed": sum(v["pass"] for k, v in evals.items() if k != "B1_shuffle_collapsed"),
        "total": 3,
        "design_note": "生成协议与阶段A一致；偏好严格作为journal可重算统计量，不注入prompt/权重——防Goodhart（只许长不许造）",
    }
    out = REPORT_PATH if not smoke else Path("/workspace/v2/phase_b_smoke_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[phaseB] DONE {report['passed']}/3 -> {out}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run(args.turns, args.seed, args.smoke, args.fresh)


if __name__ == "__main__":
    main()
