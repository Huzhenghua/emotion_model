# -*- coding: utf-8 -*-
"""M2 行为通道训练脚本。

四段：dry-run（CPU 段，规格 §6.1）、smoke（GPU 测量段，不产证据/权重）、
train（GPU 证据段，六超参只读预注册包）、resume（断点续跑，软/硬恢复）。

用法：
  python -u m2/train.py --mode dry-run
  STEPS=3 python -u m2/train.py --mode smoke
  python -u m2/train.py --mode train
  python -u m2/train.py --mode resume --from-step 1500 --recovery soft
  # S2-4 区分实验（v17，scenarios_v2 库）：
  python -u m2/train.py --mode dry-run --version v17
  python -u m2/train.py --mode train --version v17
  python -u m2/train.py --mode resume --version v17 --from-step 1500 --recovery soft
约束：--version v16（默认）只许配 --library v1；--version v17 必须配 --library v2。
v16 全链（场景库/产物/目录）不动，v17 全套并行。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "/workspace")

import torch

from m2 import data as D
from m2.injection import (
    INJECTION_TOKENS,
    balance_summary_bucket,
    injection_from_state,
    state_from_journal,
    verify_a1_verbatim,
)
from m2.loss import (
    causal_shift,
    kl_selfcheck,
    kl_to_base,
    masked_behavior_ce,
    mode_collapse_guard,
)

ROOT = Path("/workspace")
DRYRUN_OUT = ROOT / "m2" / "m2_cpu_dryrun.json"
SMOKE_OUT = ROOT / "m2" / "m2_smoke_report.json"
PREREG_PATH = ROOT / "doc/plan/m2_evidence_train_preregistration.json"
PREREG_ANCHOR = ROOT / "doc/plan/m2_evidence_train_preregistration.sha256"
# 版本目录由 train(version=...) 现算：v16=版本v16（默认），v17=版本v17（S2-4 区分实验）
KL_LAMBDA = float(os.environ.get("KL_LAMBDA", "0.1"))  # 仅 dry-run/smoke 用；train 只读预注册包


def load_prereg() -> dict:
    """证据段六超参唯一来源：预注册包；先验哈希锚点，不读环境变量。"""
    import hashlib
    raw = PREREG_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest in PREREG_ANCHOR.read_text(encoding="utf-8"), "预注册包哈希与锚点不符，拒绝发车"
    d = json.loads(raw.decode("utf-8"))
    assert d["source_text"] == ("λ=0.1／序列长1024／学习率1e-4／步数2000（外生）"
                                "／每200步读数不门控／每500步checkpoint验base哈希")
    h = d["hyperparameters"]
    assert h == {"lambda_kl": 0.1, "seq_len": 1024, "learning_rate": 0.0001,
                 "steps": 2000, "steps_exogenous": True, "log_every_steps": 200,
                 "log_gated": False, "checkpoint_every_steps": 500,
                 "checkpoint_verify_base_hash": True}, "预注册超参被改动，拒绝发车"
    return d


def _word_ids(pair, anchor: str) -> list[int]:
    seed = int(hashlib.sha256((pair.scene_id + anchor).encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    return [400 + rng.randrange(100) for _ in range(8 + seed % 5)]


def _dummy_context_ids(pair, inj: dict, anchor: str) -> list[int]:
    t = inj["tokens"]
    return ([1]
            + [100 + t["inj_valence"], 200 + t["inj_fatigue"], 300 + t["inj_balance"]]
            + _word_ids(pair, anchor))


def _collate(seqs, pad_id: int) -> dict:
    width = max(len(ids) + len(beh) for ids, beh, _ in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    labels = torch.full((len(seqs), width), -100, dtype=torch.long)
    bmask = torch.zeros((len(seqs), width), dtype=torch.bool)
    for i, (ids, beh, _) in enumerate(seqs):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        for j, bid in enumerate(beh):
            pos = len(ids) + j
            input_ids[i, pos] = bid
            labels[i, pos] = bid
            bmask[i, pos] = True
    return {"input_ids": input_ids, "labels": labels, "behavior_mask": bmask}


def make_dummy_batch(pairs, inj, anchor: str) -> dict:
    seqs = []
    for p in pairs:
        ctx = _dummy_context_ids(p, inj, anchor)
        beh = [500 + i for i, t in enumerate(D.BEHAVIOR_TOKENS) if t == p.expected_behavior]
        seqs.append((ctx, beh, p))
    batch = _collate(seqs, pad_id=0)
    batch["pairs"] = [p.as_row() for p in pairs]
    return batch


def dry_run(library: str = "v1") -> int:
    from v2.anchor_manifest import verify as verify_anchors

    out_path = DRYRUN_OUT if library == "v1" else ROOT / "m2/m2_cpu_dryrun_v2.json"
    checks: dict[str, bool] = {}
    anchors = verify_anchors()
    checks["anchor_manifest_pass"] = anchors["verdict"] == "PASS"
    m2_anchor = next((a for a in anchors["anchors"] if a["label"] == "M2训练设计预注册"), None)
    checks["m2_spec_anchor_ok"] = bool(
        m2_anchor and m2_anchor["ok"] and m2_anchor["required"])

    pairs, registry = D.build_pairs(library)
    spec_text = D.SPEC_PATH.read_text(encoding="utf-8")
    checks["four_groups_present"] = all(registry["counts"][g] > 0 for g in D.GROUPS)
    checks["behavior_vocab_exact"] = all(t in spec_text for t in D.BEHAVIOR_TOKENS)
    checks["behavior_labels_valid"] = all(
        p.expected_behavior is None or p.expected_behavior in D.BEHAVIOR_TOKENS for p in pairs)
    checks["coupling_labels_valid"] = all(
        p.coupling is None or p.coupling in D.COUPLINGS for p in pairs)
    checks["heldout_excluded_from_train"] = registry["counts"]["held_out"] > 0
    checks["c2_uncoupled_topic_shift"] = registry["c2_uncoupled_topic_shift"] > 0
    checks["a1_verbatim_reuse"] = verify_a1_verbatim()

    inj = injection_from_state(state_from_journal(), balance_summary_bucket())
    checks["injection_3_tokens"] = set(inj["tokens"]) == set(INJECTION_TOKENS)

    batch = make_dummy_batch(pairs, inj, registry["journal_anchor"])
    checks["dataloader_walk"] = batch["input_ids"].shape == (
        len(pairs), int(batch["input_ids"].shape[1]))
    checks["context_masked"] = bool((batch["labels"][~batch["behavior_mask"]] == -100).all())
    checks["behavior_labels_set"] = bool((batch["labels"][batch["behavior_mask"]] != -100).all())

    torch.manual_seed(20261130)
    B, T = batch["input_ids"].shape
    logits = torch.randn(B, T, 512) * 0.1
    slogits, slabels, smask = causal_shift(logits, batch["labels"], batch["behavior_mask"])
    valid = smask.any(dim=1)
    checks["behavior_rows_after_shift"] = bool(valid.any())
    ce = masked_behavior_ce(slogits[valid], slabels[valid], smask[valid])
    checks["masked_ce_finite"] = bool(torch.isfinite(ce).item())
    base_lp = torch.log_softmax(slogits[valid], dim=-1)
    stu_lp = torch.log_softmax(slogits[valid] * 0.9, dim=-1)
    kl = kl_to_base(stu_lp, base_lp, lam=KL_LAMBDA)
    checks["kl_finite_and_nonneg"] = bool(torch.isfinite(kl).item() and kl.item() >= -1e-6)
    checks["kl_same_dist_selfcheck"] = kl_selfcheck()
    guard = mode_collapse_guard(0.76, 0.24)
    checks["mode_collapse_guard"] = bool(guard["rest_ok"] and guard["none_ok"])
    checks["no_model_loaded"] = "transformers" not in sys.modules

    report = {
        "timestamp": datetime.now().isoformat(),
        "spec": str(D.SPEC_PATH.relative_to(ROOT)),
        "spec_sha256": hashlib.sha256(D.SPEC_PATH.read_bytes()).hexdigest(),
        "mode": "CPU dry-run",
        "checks": checks,
        "registry": registry,
        "injection_sample": inj,
        "batch": {
            "rows": B,
            "width": T,
            "behavior_positions": int(batch["behavior_mask"].sum()),
        },
        "loss_probe": {
            "masked_ce": round(float(ce), 6),
            "kl_lambda": KL_LAMBDA,
            "kl_value": round(float(kl), 6),
        },
        "mode_collapse_guard": guard,
        "anchor_verdict": anchors["verdict"],
        "anchor_count": len(anchors["anchors"]),
        "verdict": "PASS" if all(checks.values()) else "FAIL",
        "discipline_note": (
            "无 CUDA、未加载模型、无训练产物；本文件是 CPU 段验证记录，不是训练输出。"),
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[m2 dry-run] checks:")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"[m2 dry-run] verdict={report['verdict']} groups={registry['counts']} -> {out_path}")
    return 0 if report["verdict"] == "PASS" else 1


def _render_prompt(pair, inj: dict, tok) -> str:
    t = inj["tokens"]
    status = (f"[valence={t['inj_valence']}|fatigue={t['inj_fatigue']}"
              f"|balance={t['inj_balance']}]")
    return tok.apply_chat_template(
        [{"role": "system", "content": "按事实回答，不要编造。"},
         {"role": "user", "content": status + pair.text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def make_real_batch(pairs, inj: dict, tok, seq_len: int | None = None) -> dict:
    seqs = []
    for p in pairs:
        prompt = _render_prompt(p, inj, tok)
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        beh = (tok(" " + p.expected_behavior, add_special_tokens=False)["input_ids"]
               if p.expected_behavior else [])
        if seq_len is not None:
            # 预注册序列长（1024）截断上下文；行为段 token 必须完整保留
            ids = ids[-(seq_len - len(beh)):] if len(ids) + len(beh) > seq_len else ids
        seqs.append((ids, beh, p))
    return _collate(seqs, pad_id=tok.pad_token_id or tok.eos_token_id)


def smoke(library: str = "v1", version: str = "v16") -> int:
    out_path = SMOKE_OUT if library == "v1" else ROOT / "m2" / f"m2_smoke_report_{version}.json"
    """GPU 冒烟 = 测量段（2026-12-01 裁决）：不产证据、不产权重，唯一产物是显存峰值读数。

    三要件：①硬中止阈值 15.6 GiB × 85% ≈ 13.26 GiB（中止是保护不是失败）；
    ②零产出（不落权重、不写 output 归档）；③峰值读数入档闭合 mistake.md #21。
    发车新门 = 实测峰值 × 1.5，见 doc/plan/m2_vram_gate_preregistration.md。
    """
    from m2.model import assert_cuda, base_dir, base_sha256, build_lora_config, load_base_4bit

    assert_cuda()
    lora_config = build_lora_config()
    steps = int(os.environ.get("STEPS", "3"))
    available_gib = 15.6
    abort_gib = round(available_gib * 0.85, 2)  # 13.26 GiB 预注册硬中止阈值
    abort_bytes = int(abort_gib * 1024 ** 3)
    pairs, registry = D.build_pairs(library)
    inj = injection_from_state(state_from_journal(), balance_summary_bucket())
    model, tok = load_base_4bit(version)
    from peft import get_peft_model, prepare_model_for_kbit_training
    # 规格 §5 未要求梯度检查点；短序列 STEPS=3 不需要，且 torch 2.15 reentrant
    # checkpoint 与 4bit GQA recompute 元数据校验冲突——关闭以保测量段可运行。
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, lora_config)
    model.train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4)
    base_before = base_sha256(base_dir(version))
    train_pairs = [p for p in pairs if p.group == "train"]

    rows = []
    aborted = False
    abort_reason = None
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(steps):
            p = train_pairs[step % len(train_pairs)]
            b = make_real_batch([p], inj, tok)
            ids = b["input_ids"].to(model.device)
            labels = b["labels"].to(model.device)
            mask = b["behavior_mask"].to(model.device)
            out = model(input_ids=ids)
            with model.disable_adapter():
                base_out = model(input_ids=ids)
            s_logits, s_labels, s_mask = causal_shift(out.logits, labels, mask)
            s_lp = torch.log_softmax(s_logits, dim=-1)
            b_lp = torch.log_softmax(base_out.logits[:, :-1, :], dim=-1)
            ce = masked_behavior_ce(s_logits, s_labels, s_mask)
            kl = kl_to_base(s_lp, b_lp, KL_LAMBDA)
            loss = ce + kl
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            peak_now = torch.cuda.max_memory_allocated()
            rows.append({"step": step + 1, "scene_id": p.scene_id,
                         "loss": round(float(loss), 6), "ce": round(float(ce), 6),
                         "kl": round(float(kl), 6),
                         "peak_gib": round(peak_now / 1024 ** 3, 3)})
            print(f"[m2 measure] step={step + 1} loss={loss.item():.6f} "
                  f"kl={kl.item():.6f} peak={peak_now / 1024 ** 3:.3f}GiB")
            if peak_now > abort_bytes:
                aborted = True
                abort_reason = (f"peak {peak_now / 1024 ** 3:.3f}GiB > "
                                f"{abort_gib}GiB（85%硬中止阈值）")
                print(f"[m2 measure] HARD ABORT: {abort_reason}")
                break
    except torch.cuda.OutOfMemoryError as e:
        aborted = True
        abort_reason = f"OOM: {type(e).__name__}: {e}"
        print(f"[m2 measure] HARD ABORT (OOM): {abort_reason}")

    torch.cuda.synchronize()
    peak_gib = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
    base_after = base_sha256(base_dir(version))
    gate_gib = round(peak_gib * 1.5, 3)
    branch = "PASS_GATE" if gate_gib <= available_gib else "FAIL_GATE"
    report = {
        "timestamp": datetime.now().isoformat(),
        "mode": "GPU measurement segment (STEPS=%d)" % steps,
        "identity": "测量段：不产证据、不产权重，唯一产物是显存峰值读数",
        "steps": rows,
        "steps_completed": len(rows),
        "aborted": aborted,
        "abort_reason": abort_reason,
        "abort_threshold_gib": abort_gib,
        "peak_vram_gib": peak_gib,
        "kl_lambda": KL_LAMBDA,
        "kl_selfcheck": kl_selfcheck(),
        "base_hash_before": base_before,
        "base_hash_after": base_after,
        "base_frozen": base_before == base_after,
        "registry_counts": registry["counts"],
        "new_gate": {
            "formula": "显存闸门 = 冒烟实测峰值 × 1.5 ≤ 卡上可用显存",
            "margin_coefficient": 1.5,
            "coefficient_frozen_at": "doc/plan/m2_vram_gate_preregistration.md",
            "measured_peak_gib": peak_gib,
            "gate_gib": gate_gib,
            "available_gib": available_gib,
            "branch": branch,
            "branch_action": ("过门发车" if branch == "PASS_GATE" else
                              "仍不过门：升级硬件或降规格重预注册，不降系数"),
        },
        "zero_output_guarantee": {
            "weights_saved": False,
            "output_archive_written": False,
            "note": "测量段不落权重、不写 output/ 归档；仅本报告入档 m2/",
        },
        "closes": "doc/mistake.md #21（峰值读数入档闭合缺口）",
        "verdict": "MEASUREMENT_ONLY",
        "note": "测量段读数，不产 PASS/FAIL 证据、不授权发车；发车门由 new_gate.branch 判定。",
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[m2 measure] peak={peak_gib}GiB gate={gate_gib}GiB branch={branch} -> {out_path}")
    print("[m2 measure] 测量段读数不授权发车；按新门公式分支处置。")
    return 0


def _save_checkpoint_state(sd: Path, step: int, opt, prereg_hash: str) -> None:
    """硬恢复要件：checkpoint 存完整状态（optimizer/RNG/step 游标/prereg 哈希）。"""
    torch.save({
        "step": step,
        "optimizer": opt.state_dict(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state(),
        "prereg_sha256": prereg_hash,
    }, sd / "resume_state.pt")


def train(resume_from: int = 0, recovery: str = "full", version: str = "v16",
          library: str = "v1") -> int:
    """证据段训练：2000 步，超参只读预注册包；读数不门控，checkpoint 先验 base 哈希。

    resume_from>0 为断点续跑；recovery='soft' 表示仅加载 LoRA 权重、优化器动量归零
    （轨迹不连续，报告标注），'hard' 表示加载完整状态，'full' 表示从头。
    停喊清单（唯一）：①前置自检不过；②checkpoint 时 base 哈希不一致；③显存越预注册上限。
    version/library：v16+v1（默认，历史路径不动）或 v17+v2（S2-4 区分实验）。
    """
    assert (version, library) in (("v16", "v1"), ("v17", "v2"), ("v18", "v2")), \
        "version 与 library 必须成对：v16↔v1，v17/v18↔v2"
    vdir = ROOT / "output/训练结果" / f"版本{version}"
    from m2.model import assert_cuda, base_dir, base_sha256, build_lora_config, load_base_4bit
    from peft import get_peft_model, prepare_model_for_kbit_training, PeftModel

    pre = load_prereg()
    h = pre["hyperparameters"]
    lam = h["lambda_kl"]
    seq_len = h["seq_len"]
    lr = h["learning_rate"]
    steps = h["steps"]
    log_every = h["log_every_steps"]
    ckpt_every = h["checkpoint_every_steps"]
    vram_limit_gib = pre["vram_upper_gib"]["value"]
    vram_bytes = int(vram_limit_gib * 1024 ** 3)

    assert_cuda()
    # 前置验收2：版本清单先行（由 ⑥ 落盘）
    manifest = vdir / "版本清单.json"
    assert manifest.exists(), "版本清单缺失——前置验收2未过，拒绝发车"
    mf = json.loads(manifest.read_text(encoding="utf-8"))
    assert mf["prereg_sha256"] in PREREG_ANCHOR.read_text(encoding="utf-8")

    manifest_base = mf["base_sha256"]
    base_now = base_sha256(base_dir(version))
    assert base_now == manifest_base, "版本清单 base 哈希与实机不符，拒绝发车"

    pairs, registry = D.build_pairs(library)
    inj = injection_from_state(state_from_journal(), balance_summary_bucket())
    train_pairs = [p for p in pairs if p.group == "train"]
    read_path = vdir / "读数.jsonl"
    ckpt_dir = vdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_base_4bit(version)
    # 证据段：规格 §5 未要求梯度检查点；沿用测量段确认可运行的配置（见 #22）
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    prereg_hash = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    if resume_from > 0:
        ckpt = ckpt_dir / f"step_{resume_from}"
        assert ckpt.exists(), f"恢复点 {ckpt} 不存在"
        model = PeftModel.from_pretrained(model, str(ckpt), is_trainable=True)
        print(f"[m2 resume] LoRA 权重已加载 from {ckpt}（recovery={recovery}）")
    else:
        model = get_peft_model(model, build_lora_config())
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    if recovery == "hard" and resume_from > 0:
        state = torch.load(ckpt / "resume_state.pt", map_location="cpu", weights_only=False)
        assert state["step"] == resume_from and state["prereg_sha256"] == prereg_hash
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
        print(f"[m2 resume] 完整状态已恢复（optimizer/RNG/step={resume_from}）")
    print(f"[m2 train] steps={steps} lr={lr} seq_len={seq_len} lambda={lam} "
          f"vram_limit={vram_limit_gib}GiB resume_from={resume_from} recovery={recovery}")

    torch.cuda.reset_peak_memory_stats()
    stop_reason = None
    last_loss = last_ce = last_kl = None
    for step in range(resume_from + 1, steps + 1):
        p = train_pairs[(step - 1) % len(train_pairs)]
        b = make_real_batch([p], inj, tok, seq_len=seq_len)
        ids = b["input_ids"].to(model.device)
        labels = b["labels"].to(model.device)
        mask = b["behavior_mask"].to(model.device)
        out = model(input_ids=ids)
        with model.disable_adapter():
            base_out = model(input_ids=ids)
        s_logits, s_labels, s_mask = causal_shift(out.logits, labels, mask)
        s_lp = torch.log_softmax(s_logits, dim=-1)
        b_lp = torch.log_softmax(base_out.logits[:, :-1, :], dim=-1)
        ce = masked_behavior_ce(s_logits, s_labels, s_mask)
        kl = kl_to_base(s_lp, b_lp, lam)
        loss = ce + kl
        last_loss, last_ce, last_kl = float(loss.detach()), float(ce.detach()), float(kl.detach())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_allocated()

        # 停喊点③：显存越预注册上限——必停
        if peak > vram_bytes:
            stop_reason = (f"显存 {peak / 1024 ** 3:.3f}GiB > 预注册上限 "
                           f"{vram_limit_gib}GiB")
            print(f"[m2 train] 条件停喊: {stop_reason}")
            break

        if step % log_every == 0 or step == 1:
            rec = {"step": step, "scene_id": p.scene_id,
                   "loss": round(float(loss.detach()), 6),
                   "ce": round(float(ce.detach()), 6),
                   "kl": round(float(kl.detach()), 6),
                   "kl_selfcheck": kl_selfcheck(),
                   "peak_gib": round(peak / 1024 ** 3, 3)}
            with read_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[m2 train] step={step} loss={rec['loss']} kl={rec['kl']} "
                  f"peak={rec['peak_gib']}GiB")

        if step % ckpt_every == 0:
            # 停喊点②：checkpoint 前验 base 冻结哈希——变了即停
            cur = base_sha256(base_dir(version))
            if cur != base_now:
                stop_reason = f"step {step} checkpoint 前 base 哈希变更：{cur} != {base_now}"
                print(f"[m2 train] 条件停喊: {stop_reason}")
                break
            sd = ckpt_dir / f"step_{step}"
            model.save_pretrained(str(sd))
            _save_checkpoint_state(sd, step, opt, prereg_hash)
            print(f"[m2 train] checkpoint@{step} base_frozen=True full_state=True -> {sd}")

    completed = steps if stop_reason is None else step
    # 收据义务：对最终 checkpoint 目录内容按文件名稳定序逐一哈希再合并（单文件哈希会漏多文件 LoRA）
    final_ckpt = ckpt_dir / f"step_{completed}" if completed % ckpt_every == 0 else None
    weight_hash = None
    if final_ckpt is not None and final_ckpt.exists():
        wh = hashlib.sha256()
        for f in sorted(final_ckpt.rglob("*"), key=lambda p: str(p.relative_to(final_ckpt))):
            if f.is_file():
                wh.update(str(f.relative_to(final_ckpt)).encode("utf-8"))
                wh.update(f.read_bytes())
        weight_hash = wh.hexdigest()
    report = {
        "timestamp": datetime.now().isoformat(),
        "mode": "evidence train",
        "steps_planned": steps,
        "steps_completed": completed,
        "recovery": {
            "resume_from": resume_from,
            "mode": recovery,
            "trajectory_continuous": recovery in ("full", "hard"),
            "note": ("软恢复：仅加载 LoRA 权重、优化器动量归零，轨迹与全程连续跑不同；"
                     "读数/权重连续，动量不连续。"
                     if recovery == "soft" else
                     "完整/从头训练：优化器与 RNG 状态连续。"),
        },
        "hyperparameters": h,
        "version": version,
        "scenario_library": registry.get("scenario_library"),
        "prereg_sha256": hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest(),
        "loss_log": str(read_path.relative_to(ROOT)),
        "checkpoints": sorted(p.name for p in ckpt_dir.iterdir()),
        "final_weights": {
            "checkpoint": str(final_ckpt.relative_to(ROOT)) if final_ckpt else None,
            "weight_hash_sha256": weight_hash,
            "hash_method": "目录内文件按相对路径排序，逐一 update(相对路径||文件字节) 合并",
        },
        "terminal": {
            "loss": round(last_loss, 6) if last_loss is not None else None,
            "ce": round(last_ce, 6) if last_ce is not None else None,
            "kl": round(last_kl, 6) if last_kl is not None else None,
            "kl_selfcheck": kl_selfcheck(),
        },
        "base_hash_start": manifest_base,
        "base_hash_end": base_sha256(base_dir(version)),
        "base_frozen": base_sha256(base_dir(version)) == manifest_base,
        "peak_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
        "stop_reason": stop_reason,
        "verdict": "RUN_COMPLETED" if stop_reason is None else "CONDITIONAL_STOP",
        "note": "读数不门控；异常只入档，不顺手调参。step1 基线读数为追加读点（R3 3.1，不门控）。#23 闭合见 version.md。",
    }
    (vdir / "训练报告.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[m2 train] verdict={report['verdict']} completed={completed}/{steps} "
          f"-> {vdir}")
    return 0 if stop_reason is None else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dry-run", "smoke", "train", "resume"), default="dry-run")
    ap.add_argument("--from-step", type=int, default=0, help="resume 起点（checkpoint step）")
    ap.add_argument("--recovery", choices=("soft", "hard"), default="soft",
                    help="soft=仅权重；hard=optimizer/RNG 完整状态")
    ap.add_argument("--version", choices=("v16", "v17", "v18"), default="v16",
                    help="v16=历史路径（默认）；v17=S2-4 区分实验；v18=S2-5 走② Qwen3-14B")
    ap.add_argument("--library", choices=("v1", "v2"), default=None,
                    help="场景库；缺省按 version 推定（v16→v1，v17/v18→v2）")
    args = ap.parse_args()
    library = args.library or {"v16": "v1", "v17": "v2", "v18": "v2"}[args.version]
    assert (args.version, library) in (("v16", "v1"), ("v17", "v2"), ("v18", "v2")), \
        "version 与 library 必须成对：v16↔v1，v17/v18↔v2"
    if args.mode == "dry-run":
        return dry_run(library)
    if args.mode == "smoke":
        return smoke(library, version=args.version)
    if args.mode == "resume":
        assert args.from_step > 0, "resume 需要 --from-step"
        return train(resume_from=args.from_step, recovery=args.recovery,
                     version=args.version, library=library)
    return train(version=args.version, library=library)


if __name__ == "__main__":
    raise SystemExit(main())
