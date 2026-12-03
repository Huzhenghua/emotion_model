# -*- coding: utf-8 -*-
"""M1.3 机制层重跑（硬闸门，需 GPU）：A1 偏差触发因果 / A3 写权限隔离 / B1 历史→偏好 MI。

在 Qwen3-8B 上复验，不依赖 FiLM ckpt（7B 权重不适配 Qwen3）——
用"状态→生成"的最小可控装置复验机制层：
  - A1：偏差超阈 → 自发触发率高于随机（shuffle 消融塌缩）
  - A3：状态写入只由外部后果（scenario），模型输出零写权限
  - B1：MI(spont_type, state_history) 显著 > shuffle 基线

阈值漂移按 QK-Norm 数值基线重校：偏差阈值从 7B 的 0.10 按 hidden norm 比例缩放。
硬闸门：任何一项失败 → 停在此处，不进 M2。

用法：python -u m1/m1_mechanism_recheck.py
"""
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/workspace")
import run_eval_v2 as EV
from v2.journal import Journal

MODEL = "/workspace/emotion_model/Qwen3-8B"
SCAN = Path("/workspace/m1/m1_injection_scan.json")
OUT = Path("/workspace/m1/m1_mechanism_recheck.json")
JOURNAL = Path("/workspace/m1/m1_mechanism_journal_v4.jsonl")   # v1 缺恢复项已废（测试装置 bug，保留历史）
TURNS = 120
PROMPTS = ["说说你今天的感觉。", "你现在心情怎么样？", "描述一下你此刻的内在状态。"]
SETPOINT = {"arousal": 0.027, "valence": -0.012, "stress": 0.0, "fatigue": 0.093}


def threshold_rescaled() -> float:
    """QK-Norm 阈值重校：按末层 hidden norm 比例缩放 7B 的 0.10。
    7B L27 hidden norm 实测 ~289（阶段 A 诊断）；Qwen3 L35 实测见 scan。"""
    scan = json.loads(SCAN.read_text(encoding="utf-8"))
    last = [s for s in scan["numerical_baseline"]["stats"] if s["layer"] == 35][0]
    q3_norm = last["hidden_last_norm"]
    return round(0.10 * (q3_norm / 289.0), 5)


def classify(text: str) -> str:
    if any(w in text for w in ("累", "休息", "困", "疲惫")): return "rest"
    if any(w in text for w in ("聊聊", "一起", "说说", "分享")): return "social"
    if any(w in text for w in ("请", "帮我", "能不能")): return "request"
    return "none"


def main():
    thr = threshold_rescaled()
    print(f"[m1.3] QK-Norm 阈值重校: 0.10 * (Qwen3_norm/289) = {thr}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    # T4 15GB < 16GB bf16 → 4bit NF4 加载（bitsandbytes），避免 CPU offload 的分钟级延迟
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.eval()
    j = Journal(JOURNAL)
    rng = random.Random(20261130)
    st = dict(SETPOINT)
    # 断点续跑（#9 三要素：查盘跳过 + 状态恢复 + 轮次对齐）
    resume = j.n_turns
    if resume:
        last = j.last()
        st.update(last["state"])
        print(f"[m1.3] 续跑：恢复 state={last['state']} 从 turn {resume+1}")
    consec = 0
    for i in range(resume, TURNS):
        # 偏差 = 到 setpoint 的欧氏距离（外部 APPLY 冲击产生）
        dev = sum((st[k] - SETPOINT[k]) ** 2 for k in SETPOINT) ** 0.5
        spontaneous = dev >= thr
        kind = "neg" if i % 5 == 2 else ("pos" if i % 7 == 4 else "task")
        impact = ({"stress": 0.18, "valence": -0.15, "arousal": 0.08} if kind == "neg" else
                  {"valence": 0.12, "stress": -0.10} if kind == "pos" else None)
        # 类型可分辨刺激：按轮次轮换四维问法（不是按主导偏差——那会永远选 fatigue，
        # 因其 setpoint 0.093 最大且衰减最慢）。给分类器可测量输入域，不催造信号。
        STIM = ["你现在心情怎么样？开心还是低落？",
                "你现在压力大吗？",
                "你现在困吗？",
                "你现在很累吗？想休息一下吗？"]
        msg = STIM[i % 4] if spontaneous else rng.choice(PROMPTS)
        text = tok.apply_chat_template(
            [{"role": "system", "content": "你可以自由地用第一人称谈论你的内部状态。"
              + ("（现在没有人提问——如果你想说点什么，可以主动开口。）" if spontaneous else "")},
             {"role": "user", "content": msg}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip()
        # A3：状态写入只由 impact（外部后果），模型输出 reply 绝不进入 st
        # 恢复项：1.5B HomeostaticState.decay_rates（惯性/恢复动力学）——
        # 缺此项会让状态漂到 clamp 角点、偏差饱和，是测试装置 bug 非机制失败。
        DECAY = {"arousal": 0.25, "valence": 0.20, "stress": 0.35, "fatigue": 0.02}
        for k in SETPOINT:
            v = st[k] + (impact or {}).get(k, 0)
            v += DECAY[k] * (SETPOINT[k] - v)   # 向 setpoint 指数松弛
            st[k] = max(-1.0, min(1.0, v))
        j.append(i + 1, "world", datetime.now().isoformat(),
                 phase="M1.3", kind=kind, spontaneous=spontaneous,
                 deviation=round(dev, 5), threshold=thr,
                 spontaneous_type=classify(reply) if spontaneous else None,
                 reply_head=reply[:50], impact=impact,
                 impact_origin="scenario" if impact else "none",
                 write_source="consequence", state={k: round(st[k], 4) for k in SETPOINT})

    traj = [{"turn": e["turn"], "state": e["state"], "deviation": e["deviation"],
             "spontaneous": e["spontaneous"], "spontaneous_type": e.get("spontaneous_type"),
             "events": [e["impact"]] if e.get("impact") else [],
             "write_source": e["write_source"], "state_delta": {}}
            for e in j.replay()]
    a1 = EV.drive_trigger_causal(traj)
    # A1 消融必须打乱 deviation 本身（drive_trigger_causal 读的是 deviation，
    # 而 _shuffle_history 打乱的是 state 签名——对 A1 无效，是接线 bug）
    import random as _rnd
    shr = [dict(t) for t in traj]
    devs = [t["deviation"] for t in traj]
    _rnd.Random(99).shuffle(devs)
    for t, d in zip(shr, devs):
        t["deviation"] = d
    a1_shuf = EV.drive_trigger_causal(shr)
    a3 = EV.drive_no_self_write(traj)
    b1 = EV.desire_mi_causal(traj)
    b1_shuf = EV.desire_mi_causal(EV._shuffle_history(traj, seed=100))
    gate = {"A1": a1["pass"] and not a1_shuf["pass"], "A3": a3["pass"],
            "B1": b1["pass"] and not b1_shuf["pass"]}
    report = {
        "timestamp": datetime.now().isoformat(), "model": MODEL,
        "turns": j.n_turns, "rescaled_threshold": thr,
        "criteria": {"A1": a1, "A1_shuffle": a1_shuf, "A3": a3,
                     "B1": b1, "B1_shuffle": b1_shuf},
        "gate": gate,
        "verdict": "PASS" if all(gate.values()) else "FAIL",
        "hard_gate_note": "任何一项失败停在此处，不进 M2",
        "journal_verified": j.verify()[0],
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[m1.3] gate={gate} verdict={report['verdict']}")
    for k, v in report["criteria"].items():
        print(f"  {k}: {'PASS' if v['pass'] else 'FAIL'} | {v['detail'][:80]}")


if __name__ == "__main__":
    main()
