# -*- coding: utf-8 -*-
"""产物链草稿（只写不跑）：bf16 底座 → 合并 LoRA → AWQ 量化 → 部署件。

依据：建造者补充条款 v2.0-补1（doc/12月阶段/云端AI简报补充条款_v2.0补1_20261215.md）。
边界：
- 默认 --dry-run：只打印将执行的命令与参数，绝不加载模型、不量化、不写权重。
- 真实执行需显式 --run，且要求 CUDA + autoawq + peft + transformers 可用；本执行者无 GPU，不执行。
- 禁止把 LoRA 直接挂到现成 Qwen3-14B-AWQ 上当部署件（条款 3b）。
- AWQ 校准集只能取自训练集；脚本校验 calib 目录与评估集目录不重叠，并回报校准集条数与 SHA。
- 云端 AI 跑完须回报：合并版权重 SHA / AWQ 配置 / 部署件 SHA / 校准集条数与 SHA。

用法（草稿，未验证）：
  # 默认 dry-run：只打印参数与校准集校验，不加载模型
  python3 m2/merge_lora_awq.py \
      --base /workspace/emotion_model/Qwen3-14B \
      --lora <LoRA adapter dir> --out-merged <dir> --out-awq <dir> \
      --calib <training-only calib jsonl> --eval <eval jsonl>
  # 真实执行（需 GPU + autoawq/peft/transformers）：加 --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_BASE = "/workspace/emotion_model/Qwen3-14B"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


def calib_check(calib: Path, eval_path: Path | None) -> tuple[int, str, list[str]]:
    """只读校验：校准集行数、SHA、与评估集的重叠（按整行文本）。"""
    calib_lines = calib.read_text(encoding="utf-8").splitlines()
    sha = hashlib.sha256("\n".join(calib_lines).encode("utf-8")).hexdigest()
    overlap: list[str] = []
    if eval_path and eval_path.exists():
        eval_lines = set(eval_path.read_text(encoding="utf-8").splitlines())
        overlap = [ln for ln in calib_lines if ln in eval_lines]
    return len(calib_lines), sha, overlap


def run_pipeline(args: argparse.Namespace) -> None:
    import torch  # noqa: F401  -- 真实执行才导入
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from awq import AutoAWQForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("无 CUDA：拒绝执行合并/AWQ 量化；按简报回报，不降底座")

    n, sha, overlap = calib_check(Path(args.calib), Path(args.eval) if args.eval else None)
    if overlap:
        raise RuntimeError(f"校准集与评估集重叠 {len(overlap)} 行，条款 3b 禁止；停止")
    print(f"[calib] rows={n} sha256={sha} overlap=0")

    base, lora = args.base, args.lora
    merged, awq_out = Path(args.out_merged), Path(args.out_awq)
    merged.mkdir(parents=True, exist_ok=True)
    awq_out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=False
    )
    model = PeftModel.from_pretrained(model, lora)
    model = model.merge_and_unload()  # bf16 底座 + LoRA 合并，非 NF4/非 AWQ
    model.save_pretrained(str(merged), safe_serialization=True)
    tok.save_pretrained(str(merged))
    print(f"[merged] dir={merged} sha256={sha256_dir(merged)}")

    quant = AutoAWQForCausalLM.from_pretrained(
        str(merged), **{"low_cpu_mem_usage": True, "use_cache": False}
    )
    tok = AutoTokenizer.from_pretrained(str(merged))
    quant.quantize(
        tokenizer=tok,
        quant_config={
            "zero_point": True,
            "q_group_size": 128,
            "w_bit": 4,
            "version": "GEMM",
        },
        calib_data=[ln for ln in Path(args.calib).read_text(encoding="utf-8").splitlines()],
    )
    quant.save_quantized(str(awq_out))
    tok.save_pretrained(str(awq_out))
    print(f"[awq] dir={awq_out} sha256={sha256_dir(awq_out)}")


def sha256_dir(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).encode())
            h.update(sha256_file(p).encode())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="bf16 → 合并 LoRA → AWQ（草稿，默认只打印不执行）")
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out-merged", required=True)
    ap.add_argument("--out-awq", required=True)
    ap.add_argument("--calib", required=True, help="只能取自训练集的校准 jsonl")
    ap.add_argument("--eval", default=None, help="评估集（用于重叠校验，只读）")
    ap.add_argument("--run", action="store_true", help="真实执行；默认 dry-run 只打印")
    args = ap.parse_args()

    if not args.run:
        print("[DRY-RUN] 不加载模型、不量化、不写权重。将执行：")
        print(json.dumps(vars(args), ensure_ascii=False, indent=2))
        n, sha, overlap = calib_check(Path(args.calib), Path(args.eval) if args.eval else None)
        print(f"[calib-check] rows={n} sha256={sha} overlap={len(overlap)}")
        return 0

    run_pipeline(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
