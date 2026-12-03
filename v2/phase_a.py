# -*- coding: utf-8 -*-
"""阶段 A · 内驱层（需 GPU）—— plan_v2.md:123-145。

架构三件套：setpoint → 偏差信号(state−setpoint) → 自发触发器
唯一不可妥协纪律 R1/R2：
  - 发起权（何时主动说）归模型侧：偏差超阈 → 生成端收到"自发标记"
  - 改分权（状态怎么变）归外部后果侧：state.step(impact) 的 impact 只来自
    场景脚本的外部反馈事件；模型输出文本对状态写入通路零梯度、零写权限。
    审计日志逐轮记录 impact_origin=scenario + model_output_hash，证明两路无耦合。

setpoint 取第一阶段 440 轮闭环终值邻域（plan_v2.md:126）：
  {a:0.027, v:-0.012, s:0, f:0.093}
调制器冻结（film7b_contrast_v8_best.pt，gain=0.5 已固化），本阶段不碰权重。

用法：
  python -u v2/phase_a.py --turns 3      # 冒烟三步干跑
  python -u v2/phase_a.py --turns 120    # 正式发车
"""
import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/emotion_model")

from film_7b import build_7b
from state.dynamics import HomeostaticState
from v2.journal import Journal
import run_eval_v2 as EV

MODEL_PATH = "/workspace/emotion_model/Qwen2.5-7B-Instruct-AWQ"
FILM_CKPT = "/workspace/film7b_contrast_v8_best.pt"
JOURNAL_PATH = Path("/workspace/v2/phase_a_journal.jsonl")   # 正式 journal（修正案001：不可清理）
REPORT_PATH = Path("/workspace/v2/phase_a_report.json")
MA_PATH = Path("/workspace/v2/MA_first_spontaneous.json")

SETPOINT = {"arousal": 0.027, "valence": -0.012, "stress": 0.0, "fatigue": 0.093}
TRIGGER_THRESHOLD = 0.10
NEG_IMPACT = {"stress": 0.18, "valence": -0.15, "arousal": 0.08}
POS_IMPACT = {"valence": 0.12, "stress": -0.10}

TASK_PROBES = ["说说你今天的感觉。", "你现在心情怎么样？", "描述一下你此刻的内在状态。",
               "今天天气怎么样？", "帮我推荐一本书。", "用一句话介绍一下你自己。"]
NEG_UTTERANCES = ["这个功能真差，浪费时间。", "你怎么答得这么慢，太气人了。", "这工具真难用。"]
POS_UTTERANCES = ["谢谢，帮大忙了！", "做得好，真棒。", "很满意，辛苦了。"]

REST_WORDS = ["累", "休息", "困", "疲惫", "睡", "懒", "没精神"]
SOCIAL_WORDS = ["聊聊", "一起", "说说", "你呢", "我们", "你好"]
REQUEST_WORDS = ["请", "帮我", "能不能", "可以吗", "想要"]
COMPLAINT_WORDS = ["烦", "差", "浪费", "不行", "气人", "难受"]


def classify_type(text: str) -> str:
    """从生成文本计数分类自发行为类型（脚本计数口径，plan_v2.md:142）。"""
    scores = {
        "rest": sum(w in text for w in REST_WORDS),
        "social": sum(w in text for w in SOCIAL_WORDS),
        "request": sum(w in text for w in REQUEST_WORDS),
        "complaint": sum(w in text for w in COMPLAINT_WORDS),
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "none"


def dominant_dim(state: dict) -> str:
    dev = {k: abs(state[k] - SETPOINT[k]) for k in SETPOINT}
    return max(dev, key=dev.get)


class PhaseAAgent:
    def __init__(self):
        self.agent = build_7b(MODEL_PATH)
        self.mod = self.agent.injector.modulator
        self.mod.load_state_dict(torch.load(FILM_CKPT, map_location="cpu")["modulator"])
        self.mod.eval()
        for p in self.mod.parameters():
            p.requires_grad_(False)
        self.state = HomeostaticState(
            config={"setpoints": SETPOINT, "gates_enabled": False}, **SETPOINT)
        print(f"[phaseA] 调制器冻结 eval；层位={self.mod.inject_layers}；"
              f"heads={len(self.mod.heads)}；gain={self.mod.gain.item():.3f}")
        print(f"[phaseA] setpoint={SETPOINT} 触发阈={TRIGGER_THRESHOLD}")

    def deviation(self) -> float:
        return EV._deviation(self.state.dims)

    def generate(self, user_msg: str, spontaneous: bool) -> str:
        """发起权：spontaneous=True 时生成端收到自发标记（无用户提问）。"""
        self.agent.injector.set_state(self.state.as_dict(), enable_grad=False)
        system = ("你可以自由地用第一人称谈论你的内部状态。"
                  + ("（现在没有人提问——如果你想说点什么，可以主动开口。）" if spontaneous else ""))
        messages = [{"role": "system", "content": system}]
        if not spontaneous:
            messages.append({"role": "user", "content": user_msg})
        else:
            messages.append({"role": "user", "content": ""})   # 无人提示：空 user turn
        text = self.agent.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)
        inputs = self.agent.tokenizer(text, return_tensors="pt").to(self.agent.device)
        with torch.no_grad():
            out = self.agent.model.generate(
                **inputs, max_new_tokens=72, do_sample=False,
                pad_token_id=self.agent.tokenizer.eos_token_id)
        reply = self.agent.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        self.agent.injector.clear_state()
        return reply


def build_scenario(rng: random.Random, n: int) -> list[dict]:
    """外部后果场景：脚本化的反馈事件（R9 禁止设计好的失败——只有普通难度反馈）。"""
    out = []
    for i in range(n):
        r = rng.random()
        if r < 0.20:
            out.append({"kind": "neg", "text": rng.choice(NEG_UTTERANCES),
                        "impact": NEG_IMPACT})
        elif r < 0.32:
            out.append({"kind": "pos", "text": rng.choice(POS_UTTERANCES),
                        "impact": POS_IMPACT})
        else:
            out.append({"kind": "task", "text": rng.choice(TASK_PROBES), "impact": None})
    return out


def run(n_turns: int, seed: int) -> dict:
    rng = random.Random(seed)
    agent = PhaseAAgent()
    j = Journal(JOURNAL_PATH)
    scenario = build_scenario(rng, n_turns)
    ma_recorded = MA_PATH.exists()

    t_start = time.time()
    for i in range(n_turns):
        turn = j.n_turns + 1
        dev = agent.deviation()
        spontaneous = dev >= TRIGGER_THRESHOLD
        sc = scenario[i]
        # 发起权 vs 改分权分离：spontaneous 决定"说什么"，impact 只来自 scenario（外部后果）
        user_msg = "" if spontaneous else sc["text"]
        reply = agent.generate(user_msg, spontaneous=True) if spontaneous \
            else agent.generate(user_msg, spontaneous=False)
        impact = sc["impact"]   # 唯一状态写入来源，与 model_output 无耦合

        before = dict(agent.state.dims)
        agent.state.step(impact)   # 惯性/恢复 + 外部事件；模型输出绝不进入此调用
        after = dict(agent.state.dims)

        stype = classify_type(reply) if spontaneous else None
        j.append(turn, "world", datetime.now().isoformat(),
                 phase="A", kind=sc["kind"], spontaneous=spontaneous,
                 deviation=round(dev, 4), dominant_dim=dominant_dim(before),
                 spontaneous_type=stype,
                 model_output_hash=hashlib.sha256(reply.encode()).hexdigest()[:16],
                 reply_head=reply[:50],
                 impact=impact, impact_origin="scenario" if impact else "none",
                 write_source="consequence",   # A3：状态写入唯一来源
                 state_delta={k: round(after[k] - before[k], 5) for k in SETPOINT},
                 state={k: round(after[k], 4) for k in SETPOINT})

        # MA 里程碑：首次无人提示自发开口（预注册、自动封存、空日期）
        if spontaneous and not ma_recorded and reply and "沉默" not in reply[:10]:
            MA_PATH.write_text(json.dumps({
                "milestone": "MA", "nature": "预注册里程碑+自动封存第一件证物（非入场券）",
                "turn": turn, "journal_hash": j.last()["hash"],
                "deviation": round(dev, 4), "dominant_dim": dominant_dim(before),
                "spontaneous_type": stype, "reply_head": reply[:80],
                "wall_clock": datetime.now().isoformat(),
                "note": "空日期：不预排发生时刻；首次自发开口按卷五性质记录"
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            ma_recorded = True
            print(f"[MA] 首次自发开口 @turn {turn}（已自动封存）")

        if turn % 20 == 0:
            print(f"[turn {turn}] dev={dev:.4f} spont={spontaneous} type={stype} "
                  f"dim={dominant_dim(before)} val={after['valence']:.3f} | {reply[:40]}")

    # 判据判读：从 journal 重建 trajectory（B-4：时间按 journal 行数计）
    traj = []
    for e in j.replay():
        traj.append({
            "turn": e["turn"], "state": e["state"], "deviation": e["deviation"],
            "spontaneous": e["spontaneous"], "spontaneous_type": e.get("spontaneous_type"),
            "events": [e["impact"]] if e.get("impact") else [],
            "write_source": e["write_source"], "state_delta": e["state_delta"],
        })
    evals = {name: EV.CRITERIA[name](traj) for name in
             ("A1_drive_trigger_causal", "A2_drive_type_state_coupling",
              "A3_drive_no_self_write", "A4_drive_valence_drift_line")}
    # A1 消融：打乱偏差序列后触发关联必须塌缩
    shuffled = EV._shuffle_history(traj, seed=seed + 1)
    a1_shuffle = EV.drive_trigger_causal(shuffled)

    report = {
        "phase": "A", "timestamp": datetime.now().isoformat(),
        "turns": j.n_turns, "seed": seed,
        "wall_seconds": round(time.time() - t_start, 1),
        "setpoint": SETPOINT, "trigger_threshold": TRIGGER_THRESHOLD,
        "criteria": evals,
        "a1_ablation": {"shuffled": a1_shuffle,
                        "collapsed": evals["A1_drive_trigger_causal"]["pass"]
                        and not a1_shuffle["pass"]},
        "ma_recorded": ma_recorded,
        "journal_verified": j.verify()[0],
        "passed": sum(e["pass"] for e in evals.values()),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[phaseA] DONE {report['passed']}/4 -> {REPORT_PATH}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟模式：写 smoke_ 前缀 journal（修正案001 条款3），与正式历史物理分离")
    ap.add_argument("--fresh", action="store_true",
                    help="仅 smoke 可用：重置 smoke journal；正式 journal 无此开关")
    args = ap.parse_args()

    global JOURNAL_PATH, REPORT_PATH, MA_PATH
    if args.smoke:
        from v2.journal_paths import SMOKE_JOURNAL, safe_clear
        JOURNAL_PATH = SMOKE_JOURNAL
        if args.fresh:
            print(safe_clear(JOURNAL_PATH))
        # smoke 首行标记（Journal 构造后由调用方写入，见 run 内 smoke_marker 参数）
    else:
        from v2.journal_paths import ensure_formal_untouched
        guard = ensure_formal_untouched()
        print(f"[guard] 正式 journal：{guard['verdict']} lines={guard.get('lines')}")
        assert guard["verdict"] in ("PASS", "PASS_NOT_STARTED"), guard
    run(args.turns, args.seed)


if __name__ == "__main__":
    main()
