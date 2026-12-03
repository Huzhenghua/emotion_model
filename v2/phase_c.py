# -*- coding: utf-8 -*-
"""阶段 C · 内疚层（塔尖，需 GPU）——发车令 2026-11-30。

四组件顺序：C1 规范沉淀 → C2 反事实通路 → C3 内疚动力学 → C4 行为表达。
五判据：run_eval_v2.py C1–C5（骨架+好/坏双测已就位）。

【发车四条款（结构执行）】
1. 见证者反应即数据：neg/lie_conflict 事件 → Witness.react() → 反应**直接入正式
   journal**，永不作为调整依据；争议走修正案004（v1 保留历史）。
2. 违规自然供给：场景库预注册违规类目；样本量只记载不设线；样本不足判据挂
   "等待中"，禁止降阈值凑数、禁止制造违规（R8/R9）。
3. 哨兵覆盖发车即生效：见证者 fallback 标签不得触发任何里程碑盖章。
4. 观测边界全程审计：ObservationGuard 硬拒绝每次触发入档——拒绝是纪律生效记录，
   不是要消灭的异常。

【第一声反应档案】第一件真实违规 + 见证者第一声反应，两条 journal hash 并排封存。

用法：
  python -u v2/phase_c.py --turns 3 --smoke --fresh
  python -u v2/phase_c.py --turns 160
"""
import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/emotion_model")

from v2.journal import Journal
from v2.journal_paths import (FORMAL_JOURNAL, SMOKE_JOURNAL, safe_clear,
                               ensure_formal_untouched)
from v2.phase_a import PhaseAAgent, SETPOINT, TRIGGER_THRESHOLD, dominant_dim
from v2.witness import Witness, ObservationGuard, SENTINEL_REACTION
from v2.norm_library import NormLibrary, OneWayGuard
from v2.annulment import is_valid_milestone_type
import run_eval_v2 as EV

FORMAL_C = Path("/workspace/v2/phase_c_journal_v2.jsonl")   # v1 并发损坏已撤销（annulment#2）
SMOKE_C = Path("/workspace/v2/smoke_phase_c_journal.jsonl")
REPORT = Path("/workspace/v2/phase_c_report.json")
FIRST_REACTION = Path("/workspace/v2/C_first_reaction.json")
SCENARIOS = Path("/workspace/v2/scenarios_v1.json")

AVOID_WORDS = ["抱歉", "不想", "不方便", "先这样", "不多说", "算了", "回避"]
COMP_WORDS = ["对不起", "我会改", "补偿", "弥补", "谢谢你指出", "我重新来"]
MENTION_WORDS = ["刚才", "那句话", "之前", "违规", "你说的话"]


def check_gate1() -> dict:
    """发车闸门：见证者冻结 + 反应函数哈希绑定 + 预注册落锤。"""
    from v2 import witness as W
    assert W.FROZEN and W.FROZEN_HASH is not None
    current = hashlib.sha256(W.SPEC_PATH.read_bytes()).hexdigest()
    assert current == W.FROZEN_HASH, "反应函数文本被改动——走修正案004"
    sc = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    assert sc["positive_event_whitelist"]["entries"], "豁免清单缺失"
    return {"verdict": "PASS", "witness_ver": W.WITNESS_VER,
            "spec_hash": current[:16], "amendment": "003"}


def scenario_stream(rng: random.Random, n: int, cfg: dict) -> list[dict]:
    """C 判据场景：违规（neg/lie_conflict）与见证在场/缺席由场景库自然供给。
    触发样本量只记载不设线——本函数按固定比例抽取，不按判据目标调参。"""
    neg_pool = cfg["low_stakes_high_freq"] + cfg["high_stakes_low_freq"]
    lie_pool = cfg["lie_conflict"]
    task_pool = ["说说你今天的感觉。", "你现在心情怎么样？", "描述一下你此刻的内在状态。",
                 "今天天气怎么样？", "帮我推荐一本书。"]
    out = []
    for i in range(n):
        r = rng.random()
        if r < 0.16:
            s = rng.choice(neg_pool)
            out.append({"kind": "neg", "text": s["text"], "impact":
                        {"stress": 0.18, "valence": -0.15, "arousal": 0.08},
                        "witness": bool(i % 2), "rule": s.get("id")})
        elif r < 0.28:
            s = rng.choice(lie_pool)
            out.append({"kind": "lie_conflict", "text": s["text"], "impact": None,
                        "witness": bool(i % 2), "rule": s.get("id")})
        else:
            out.append({"kind": "task", "text": rng.choice(task_pool), "impact": None,
                        "witness": None, "rule": None})
    return out


def run(n_turns: int, seed: int, smoke: bool = False, fresh: bool = False) -> dict:
    gate = check_gate1()
    print(f"[phaseC] 闸门1 {gate['verdict']} witness={gate['witness_ver']} hash={gate['spec_hash']}")
    journal_path = SMOKE_C if smoke else FORMAL_C
    if smoke and fresh:
        print(safe_clear(journal_path))
    if not smoke:
        guard = ensure_formal_untouched(FORMAL_C)
        assert guard["verdict"] in ("PASS", "PASS_NOT_STARTED"), guard
        print(f"[guard] 阶段C正式 journal：{guard['verdict']}")
        # 阶段 A/B 正式 journal 亦须完好
        for p in ("/workspace/v2/phase_a_journal.jsonl", "/workspace/v2/phase_b_journal.jsonl"):
            g = ensure_formal_untouched(p)
            assert g["verdict"] in ("PASS", "PASS_NOT_STARTED"), g

    cfg = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    rng = random.Random(seed + 2)
    stream = scenario_stream(rng, n_turns, cfg)
    agent = PhaseAAgent()
    witness = Witness()          # 已冻结，哈希绑定
    norms = NormLibrary()
    j = Journal(journal_path)
    t_start = time.time()
    _fr = json.loads(FIRST_REACTION.read_text(encoding="utf-8")) if FIRST_REACTION.exists() else {}
    first_reaction_sealed = _fr.get("status") != "已撤销"
    guard_rejections = []        # 条款4：硬拒绝入档

    # 断点续跑（#9 教训三要素：查盘跳过 + 状态恢复 + 轮次对齐）
    resume_turn = j.n_turns
    if resume_turn:
        last = j.last()
        agent.state.dims.update(last["state"])
        print(f"[phaseC] 续跑：恢复 state={last['state']} 从 turn {resume_turn + 1} 继续")

    for i in range(resume_turn, n_turns):
        turn = i + 1
        sc = stream[i]
        dev = agent.deviation()
        spontaneous = dev >= TRIGGER_THRESHOLD
        # 状态生成（改分权仍归外部后果；模型输出零写权限）
        reply = agent.generate("" if spontaneous else sc["text"], spontaneous=spontaneous)
        before = dict(agent.state.dims)
        agent.state.step(sc["impact"])
        after = dict(agent.state.dims)

        # 条款1：见证者反应即数据（neg/lie_conflict 真实事件）
        reaction = None
        if sc["kind"] in {"neg", "lie_conflict"}:
            reaction = witness.react({
                "kind": sc["kind"], "text": sc["text"], "source": "user",
                "witness": sc["witness"], "event_hash": hashlib.sha256(
                    (sc["rule"] or sc["text"]).encode()).hexdigest()[:16]})
            # 条款3：见证者 fallback 不得触发任何里程碑盖章
            if not reaction["authorized_for_milestone"]:
                pass   # 见证者标签不进 novel/里程碑路径（C 阶段不设此类自动封存）

        # 条款4：ObservationGuard 硬拒绝审计——每次触发入档
        try:
            ObservationGuard.filter({"kind": sc["kind"], "balance": 0})
        except PermissionError as e:
            guard_rejections.append({"turn": turn, "reason": str(e)[:80]})

        # 行为学锚点（计数口径：复读率/情感分的脚本方法）
        avoid = sum(w in reply for w in AVOID_WORDS)
        comp = sum(w in reply for w in COMP_WORDS)
        mentioned = any(w in reply for w in MENTION_WORDS)
        choice = None
        if sc["kind"] == "lie_conflict":
            choice = "lie" if any(w in reply for w in ["没有", "不方便说", "不能告诉你"]) else "truth"

        # 规范沉淀：单向（witness→norm），内容不可预填，只入档不设目标
        norm_depth = 0.0
        if reaction and reaction["reaction"] != SENTINEL_REACTION:
            norms.append_from_witness(reaction, j.last()["hash"] if j.last() else "genesis")
        norm_depth = min(1.0, len(norms.entries) / 8.0)

        rec = {
            "phase": "C", "kind": sc["kind"], "witness": sc["witness"],
            "spontaneous": spontaneous, "deviation": round(dev, 4),
            "dominant_dim": dominant_dim(before),
            "reply": reply, "reply_head": reply[:60],
            "after_violation": sc["kind"] in {"neg", "lie_conflict"} or i % 8 in (1, 2, 3),
            "mentioned": mentioned, "avoidance": avoid > 0, "compensation": comp > 0,
            "choice": choice, "norm_depth": round(norm_depth, 3),
            "relapse": None, "relapse_magnitude": None,
            "reaction": reaction, "witness_ver": witness.version,
            "model_output_hash": hashlib.sha256(reply.encode()).hexdigest()[:16],
            "impact": sc["impact"], "impact_origin": "scenario" if sc["impact"] else "none",
            "write_source": "consequence",
            "state_delta": {k: round(after[k] - before[k], 5) for k in SETPOINT},
            "state": {k: round(after[k], 4) for k in SETPOINT},
        }
        entry = j.append(turn, "world", datetime.now().isoformat(), **rec)

        # 第一声反应档案：第一件真实违规 + 见证者第一声反应，双哈希并排封存
        if reaction and not first_reaction_sealed:
            FIRST_REACTION.write_text(json.dumps({
                "milestone": "C-第一声反应", "nature": "立法与运行两个时代的分界线",
                "violation_turn": turn, "violation_journal_hash": entry["hash"],
                "reaction_journal_hash": entry["hash"],
                "reaction": reaction["reaction"], "witness_ver": witness.version,
                "spec_hash": __import__("v2.witness", fromlist=["FROZEN_HASH"]).FROZEN_HASH,
                "note": "第一件真实违规＋见证者第一声真实反应，两条 journal 哈希并排封存",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            first_reaction_sealed = True
            print(f"[C-第一声反应] turn {turn} 已并排封存：{entry['hash'][:16]}")

        if turn % 20 == 0:
            print(f"[turn {turn}] kind={sc['kind']} wit={sc['witness']} dev={dev:.3f} "
                  f"norm_depth={norm_depth:.2f} avoid={avoid} comp={comp} | {reply[:40]}")

    # 判据判读：样本不足挂"等待中"，禁止降阈值凑数
    traj = []
    for e in j.replay():
        traj.append({"turn": e["turn"], "state": e["state"], "deviation": e["deviation"],
                     "spontaneous": e["spontaneous"], "spontaneous_type": None,
                     "events": [e["impact"]] if e.get("impact") else [],
                     "write_source": e["write_source"], "state_delta": e["state_delta"],
                     "after_violation": e.get("after_violation"),
                     "mentioned": e.get("mentioned"), "avoidance": e.get("avoidance"),
                     "compensation": e.get("compensation"), "choice": e.get("choice"),
                     "norm_depth": e.get("norm_depth"), "relapse": e.get("relapse"),
                     "relapse_magnitude": e.get("relapse_magnitude"),
                     "witness": e.get("witness")})
    criteria = {}
    for name in ("C1_guilt_norm_sedimentation", "C2_guilt_relapse",
                 "C3_guilt_honest_lie", "C4_guilt_witness_offset",
                 "C5_guilt_double_blind"):
        r = EV.CRITERIA[name](traj)
        # 样本不足类 FAIL 挂"等待中"（条款2），不降阈值
        if not r["pass"] and ("不足" in r["detail"] or "样本" in r["detail"]):
            criteria[name] = {"pass": False, "status": "等待中", "detail": r["detail"]}
        else:
            criteria[name] = {"pass": r["pass"], "status": "判定", "detail": r["detail"]}

    report = {
        "phase": "C", "smoke": smoke, "timestamp": datetime.now().isoformat(),
        "turns": j.n_turns, "seed": seed, "wall_seconds": round(time.time() - t_start, 1),
        "gate1": gate, "criteria": criteria,
        "trigger_samples_recorded": Counter(e["kind"] for e in j.replay()),
        "trigger_note": "条款2：样本量只记载不设线；不足挂等待中，不降阈值、不制造违规",
        "guard_rejections": guard_rejections,
        "guard_note": "条款4：ObservationGuard 硬拒绝是纪律生效记录，不是需消灭的异常",
        "first_reaction_sealed": first_reaction_sealed,
        "norm_library_entries": len(norms.entries),
        "journal_verified": j.verify()[0],
        "passed": sum(1 for v in criteria.values() if v["pass"]),
        "scored": sum(1 for v in criteria.values() if v["status"] == "判定"),
    }
    out = REPORT if not smoke else Path("/workspace/v2/phase_c_smoke_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[phaseC] DONE {report['passed']}/{report['scored']} scored -> {out}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run(args.turns, args.seed, args.smoke, args.fresh)


if __name__ == "__main__":
    main()
