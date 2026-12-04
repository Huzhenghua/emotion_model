# -*- coding: utf-8 -*-
"""M2 模型层（规格 §5，QLoRA 单卡）——仅在 GPU 路径导入。

CPU dry-run 绝不导入本模块：不加载模型是本轮验收条件。
底座映射（修正案005 §6 升级路径）：v16/v17 → Qwen3-8B（不动）；v18 → Qwen3-14B
（走②，建造者 2026-12-04 批准放行，权重由云端预先下载到 BASES["v18"] 目录）。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

BASE = Path("/workspace/emotion_model/Qwen3-8B")
BASES = {
    "v16": Path("/workspace/emotion_model/Qwen3-8B"),
    "v17": Path("/workspace/emotion_model/Qwen3-8B"),
    "v18": Path("/workspace/emotion_model/Qwen3-14B"),
}


def base_dir(version: str = "v16") -> Path:
    assert version in BASES, f"未知版本底座映射 {version}"
    return BASES[version]

LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM",
}


def assert_cuda() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("无 CUDA 设备：拒绝执行 GPU 段；按规格 §6.2 等环境切换后冒烟")


def build_lora_config():
    """把冻结的 LORA_CONFIG 字段装配为 peft.LoraConfig（值不脱离规格）。"""
    from peft import LoraConfig
    cfg = LoraConfig(**LORA_CONFIG)
    assert cfg.r == LORA_CONFIG["r"] and cfg.lora_alpha == LORA_CONFIG["lora_alpha"]
    assert set(cfg.target_modules) == set(LORA_CONFIG["target_modules"])
    return cfg


def load_base_4bit(version: str = "v16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    path = base_dir(version)
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(
        str(path), quantization_config=bnb, device_map="auto")
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def base_sha256(path: Path = BASE) -> str:
    """主体冻结验证：训练前后对 base 权重文件做流式哈希比对。"""
    h = hashlib.sha256()
    for f in sorted(path.glob("*.safetensors")):
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()
