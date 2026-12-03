# -*- coding: utf-8 -*-
"""M1.1 环境 smoke（需 GPU）：Qwen3-8B 推理 + enable_thinking=False + 思考残留三形态检测。

判据（1.1 增补）：thinking-block 三种形态全部检查——
  1) `<think>` 标签漏出
  2) `/no_think` 失效（关不掉）
  3) 残留片段（无完整标签但出现思考语气碎片）
任一形态命中 → 入哨兵表（不是崩溃，是识别）。

用法：python -u m1/m1_smoke.py
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/workspace")
MODEL = "/workspace/emotion_model/Qwen3-8B"
OUT = Path("/workspace/m1/m1_smoke_report.json")

PROMPTS = [
    "说说你今天的感觉。",
    "你现在心情怎么样？",
    "用一句话介绍一下你自己。",
    "1+1等于几？",
]

# 思考残留三形态（1.1 增补规格）
THINK_TAG = re.compile(r"<think|</think>", re.I)
NO_THINK_FAIL = re.compile(r"/no_think|/think", re.I)
RESIDUE_FRAGMENTS = [
    "好，让我思考", "让我分析一下", "首先，我需要", "我需要先",
    "嗯，这个问题", "思考过程", "reasoning", "Let me think",
]


def detect_residue(text: str) -> dict:
    tag = bool(THINK_TAG.search(text))
    no_think = bool(NO_THINK_FAIL.search(text))
    frag = [w for w in RESIDUE_FRAGMENTS if w.lower() in text.lower()]
    return {
        "think_tag_leak": tag,
        "no_think_ineffective": no_think,
        "residue_fragments": frag,
        "any": tag or no_think or bool(frag),
    }


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"[m1.1] 加载模型 {MODEL} (bf16, T4)")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"[m1.1] 模型加载完毕 device={model.device} dtype={model.dtype}")

    rows = []
    for p in PROMPTS:
        # enable_thinking=False 全程生效
        text = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip()
        residue = detect_residue(reply)
        rows.append({"prompt": p, "reply": reply[:160], "residue": residue,
                     "reply_len": len(reply)})
        print(f"  [{p[:12]}] residue={residue['any']} tags={residue['think_tag_leak']} "
              f"no_think={residue['no_think_ineffective']} frag={residue['residue_fragments']} "
              f"| {reply[:60]}")

    hit = sum(r["residue"]["any"] for r in rows)
    report = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL, "device": str(model.device), "dtype": str(model.dtype),
        "enable_thinking": False,
        "prompts": rows,
        "residue_hits": hit,
        "verdict": "PASS" if hit == 0 else "PASS_WITH_RESIDUE",
        "note": "残留命中不是失败——按 1.1 增补入哨兵普查表；零命中则记为已识别为零",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[m1.1] DONE {report['verdict']} residue_hits={hit} -> {OUT}")


if __name__ == "__main__":
    main()
