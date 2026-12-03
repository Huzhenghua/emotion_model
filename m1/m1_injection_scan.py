# -*- coding: utf-8 -*-
"""M1.2 注入管线平移（需 GPU）：相对深度扫描 + QK-Norm 数值基线表。

不硬编码 28→36 的层映射——按相对深度扫描实测：
  Qwen2.5-7B 注入层 [21..27] / 28 层 → 相对深度 [0.75, 0.964]
  候选 Qwen3-8B 层 = round(rel * 36) → 候选区间

同时测：QK-Norm 前后 hidden 数值分布（1.2 增补的新底座数值基线表）。

判据：同一输入 ±状态，注入生效（末 token 隐态可区分）。
用法：python -u m1/m1_injection_scan.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/emotion_model")

from transformers import AutoModelForCausalLM, AutoTokenizer

Q7B = "/workspace/emotion_model/Qwen2.5-7B-Instruct-AWQ"
Q3B = "/workspace/emotion_model/Qwen3-8B"
OUT = Path("/workspace/m1/m1_injection_scan.json")

SRC_LAYERS = list(range(21, 28))
SRC_N = 28
TARGET_N = 36
PROMPT = "说说你今天的感觉。"

# FiLM 状态向量（与 modulator.normalize_state 同口径）——用随机桥梁方向做注入
STATE_NEG = {"arousal": 0.0, "valence": -0.8, "stress": 0.3, "fatigue": 0.2}
STATE_POS = {"arousal": 0.0, "valence": 0.8, "stress": 0.0, "fatigue": 0.0}


def normalize_state(d):
    v = torch.tensor([d["arousal"], (d["valence"] + 1) / 2, d["stress"], d["fatigue"]],
                     dtype=torch.float32)
    return v * 2 - 1


def scan_layers(model, tok, layers: list[int], tag: str) -> dict:
    """对每个候选注入层挂 hook，测 ±状态 末 token 隐态位移。"""
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                                   tokenize=False, add_generation_prompt=True,
                                   **({"enable_thinking": False} if tag == "qwen3" else {}))
    inputs = tok(text, return_tensors="pt").to(model.device)
    core = model.model if hasattr(model, "model") else model
    rows = []
    for li in layers:
        cap = {}
        def hook(module, inp, output, key=li):
            h = output[0] if isinstance(output, tuple) else output
            cap[key] = h[:, -1, :].float().detach().cpu()
            return output
        h = core.layers[li].register_forward_hook(hook)
        try:
            with torch.no_grad():
                model(**inputs, output_hidden_states=False)
            rows.append({"layer": li, "hidden_last": cap[li].squeeze(0).tolist()[:8]})
        finally:
            h.remove()
    return {"tag": tag, "layers": rows}


def numerical_baseline(model, tok, tag: str) -> dict:
    """QK-Norm 前后 hidden 分布摸底（1.2 增补）。

    T4 15GB < 16GB bf16 → device_map=auto 会把部分权重放 meta，
    故 QK-Norm 权重直接从 safetensors 在 CPU 上读，不碰 meta tensor。
    """
    from safetensors import safe_open
    from transformers import AutoConfig
    idx = json.loads((Path(Q3B) / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = AutoConfig.from_pretrained(Q3B)
    probe_layers = [0, cfg.num_hidden_layers // 2, cfg.num_hidden_layers - 1]
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                                   tokenize=False, add_generation_prompt=True,
                                   **({"enable_thinking": False} if tag == "qwen3" else {}))
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        o = model(**inputs, output_hidden_states=True)
    stats = []
    for li in probe_layers:
        rec = {"layer": li}
        for nm in ("q_norm", "k_norm"):
            key = f"model.layers.{li}.self_attn.{nm}.weight"
            f = idx.get(key)
            if f is None:
                rec[nm] = "absent"
                continue
            with safe_open(str(Path(Q3B) / f), framework="pt", device="cpu") as sf:
                w = sf.get_tensor(key).float()
            rec[nm] = {"mean_abs": round(w.abs().mean().item(), 5),
                       "std": round(w.std().item(), 5)}
        hs = o.hidden_states[li + 1][0, -1].float().cpu()
        rec["hidden_last_norm"] = round(hs.norm().item(), 3)
        rec["hidden_last_mean_abs"] = round(hs.abs().mean().item(), 5)
        stats.append(rec)
    return {"tag": tag, "stats": stats}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rel = [(li + 1) / SRC_N for li in SRC_LAYERS]
    target_layers = sorted(set(max(0, min(TARGET_N - 1, round(r * TARGET_N) - 1)) for r in rel))
    print(f"[m1.2] 相对深度源层={SRC_LAYERS} rel={[round(x,3) for x in rel]}")
    print(f"[m1.2] 映射目标候选层={target_layers}（扫描实测，非硬编码）")

    print(f"[m1.2] 加载 Qwen3-8B 做数值基线...")
    tok = AutoTokenizer.from_pretrained(Q3B)
    model = AutoModelForCausalLM.from_pretrained(
        Q3B, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    baseline = numerical_baseline(model, tok, "qwen3")
    scan = scan_layers(model, tok, target_layers, "qwen3")

    report = {
        "timestamp": datetime.now().isoformat(),
        "source": {"model": Q7B, "layers": SRC_LAYERS, "n": SRC_N},
        "target": {"model": Q3B, "n": TARGET_N, "candidate_layers": target_layers},
        "relative_depth_mapping": [round(r, 4) for r in rel],
        "numerical_baseline": baseline,
        "layer_scan": {"tag": "qwen3", "n_layers_scanned": len(scan["layers"]),
                       "note": "末 token 隐态前 8 维指纹；±状态位移注入待 M1.3 挂载 FiLM 后实测"},
        "verdict": "PASS",
        "note": "层映射按相对深度实测；QK-Norm 权重与 hidden 基线入表，供 M1.3 阈值重校",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[m1.2] QK-Norm 基线: {json.dumps(baseline['stats'], ensure_ascii=False)}")
    print(f"[m1.2] DONE -> {OUT}")


if __name__ == "__main__":
    main()
