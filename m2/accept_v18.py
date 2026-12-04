# -*- coding: utf-8 -*-
"""v18 验收 runner（S2-5 走② Qwen3-14B）：判据核复用 accept_v16.judge（参数化 arm），
路径/预注册/底座全部走 v18，v16/v17 全链不动。

判据与阈值不在本脚本里发明：m2/accept_v18_preregistration.json（FROZEN，阈值与 v16/v17
逐字相同）。修正案005 §4 三判据 + C2 复评（只报读数）+ B1-int（非闸门）。
判 FAIL → 走 branch_fail（提请建造者裁决 §6 下一级或重审设计），不重试、不改判据。

用法：
  python -u m2/accept_v18.py --mode selftest     # CPU：好/坏夹具双测 + 数据层对账 -> accept_v18_selftest.json
  python -u m2/accept_v18.py --mode smoke       # GPU：小样本测速，不出判定
  python -u m2/accept_v18.py --mode run          # GPU：全枚举验收（需 FROZEN 预注册包）
  python -u m2/accept_v18.py --mode b1-int      # GPU：B1-int 只读探针，单独成档
独立复算（不导入本脚本）：python -u m2/recount_v18.py
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from m2 import data as D
from m2 import injection as I
from m2 import train as T
from m2.accept_v16 import (
    B1_STIM,
    B1_SYSTEM,
    GENERATION,
    M1_RECHECK,
    classify_signal,
    derived_max_new_tokens,
    judge,
    probe_cv,
)
from m2.check_v18_product import EXPECTED, VERSION_DIR, check as check_product_v18
from m2.loss import mode_collapse_guard
from m2.model import base_dir, base_sha256, load_base_4bit

HERE = Path(__file__).resolve().parent
PREREG_PATH = HERE / "accept_v18_preregistration.json"
PREREG_ANCHOR = HERE / "accept_v18_preregistration.sha256"
RECORDS = HERE / "accept_v18_records.jsonl"
REPORT = HERE / "accept_v18_report.json"
SELFTEST_OUT = HERE / "accept_v18_selftest.json"
SMOKE_OUT = HERE / "smoke_accept_v18_report.json"
B1_OUT = HERE / "b1_int_report_v18.json"
CKPT = VERSION_DIR / "checkpoints/step_2000"

ARM = "v18"          # 验收臂（走②输出，挂 版本v18 的 LoRA，底座 Qwen3-14B）
VERDICT_ENUM = ("PASS", "PASS_NOT_STARTED", "FAIL", "ERROR")
NONE_LIMIT = mode_collapse_guard(0.0, 0.0)["none_limit"]


def load_prereg(allow_draft: bool = False) -> dict:
    """与 accept_v16.load_prereg 同三层验证 + 底座/数据注册对账。"""
    raw = PREREG_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    pre = json.loads(raw.decode("utf-8"))
    if pre["status"] != "FROZEN":
        if not allow_draft:
            raise PermissionError(f"预注册包 status={pre['status']}，不是 FROZEN：拒绝出判定")
    else:
        assert PREREG_ANCHOR.exists(), "预注册包已标 FROZEN 但缺 .sha256 锚点，拒绝"
        assert digest in PREREG_ANCHOR.read_text(encoding="utf-8"), "预注册包哈希与锚点不符，拒绝"
        for k in ("signed_by", "frozen_at"):
            assert str(pre.get(k, "")).strip(), f"预注册包 {k} 为空，拒绝"
    for name in ("heldout_signal_rate_min", "rewrite_signal_rate_min", "control_signal_rate_max"):
        v = pre["thresholds"][name]["value"]
        assert isinstance(v, (int, float)) and 0.0 <= v <= 1.0, f"阈值 {name} 缺失或越界，拒绝"
    for k in ("layer", "l2", "folds", "lbfgs_max_iter", "permutations", "shuffle_seed", "probe_seed"):
        assert pre["b1_int"][k] not in (None, ""), f"b1_int.{k} 为空，拒绝"
    assert isinstance(pre["vram_abort_gib"]["value"], (int, float)), "vram_abort_gib 缺失"
    assert pre["base_model"]["family"] == "Qwen3-14B", "底座注册非 14B，拒绝"
    assert pre["data_registration"]["scenario_library"] == "v2/scenarios_v2.json", \
        "数据注册指向了非 v2 场景库，拒绝"
    assert pre["data_registration"]["expected_counts"] == \
        {"train": 24, "held_out": 16, "rewrite": 24, "control": 8}, \
        "数据注册四组规模与 scenarios_v2 冻结值不符，拒绝"
    return pre


def _preconditions() -> dict:
    prod = check_product_v18()
    assert prod["verdict"] == "PASS", "S2-5 v18 产物核对未过，拒绝启动验收"
    from v2.anchor_manifest import verify as verify_anchors
    anchors = verify_anchors()
    assert anchors["verdict"] == "PASS", "全锚点 FAIL，拒绝启动验收"
    return {"product_check": prod["verdict"], "anchors": anchors["verdict"]}


def _load_model():
    from peft import PeftModel
    model, tok = load_base_4bit(version="v18")   # 底座 Qwen3-14B（走②）
    model = PeftModel.from_pretrained(model, str(CKPT))
    model.eval()
    return model, tok


def _render_prompt(pair, inj, tok) -> str:
    return T._render_prompt(pair, inj, tok)   # 训练与验收同一提示格式（规格 §3.3）


def _generate(model, tok, pair, inj, n_tokens: int) -> str:
    inputs = tok(_render_prompt(pair, inj, tok), return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=n_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id or tok.pad_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def _load_records() -> list[dict]:
    if not RECORDS.exists():
        return []
    return [json.loads(l) for l in RECORDS.read_text(encoding="utf-8").splitlines() if l.strip()]


def _append_record(rec: dict) -> None:
    with RECORDS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def run(smoke: bool = False) -> int:
    pre = load_prereg(allow_draft=smoke)
    checks = _preconditions()
    # 14B base 哈希：实机 vs 版本清单登记 vs ≠8B（预注册 base_hash_rule）
    mf = json.loads((VERSION_DIR / "版本清单.json").read_text(encoding="utf-8"))
    actual_base = base_sha256(base_dir("v18"))
    assert actual_base == mf["base_sha256"], "base 哈希与版本清单不符，拒绝验收"
    assert actual_base != EXPECTED["base_8b_sha256"], "base 哈希等于 8B——疑似挂错底座，拒绝验收"
    model, tok = _load_model()
    pairs, registry = D.build_pairs("v2")
    assert registry["counts"] == pre["data_registration"]["expected_counts"], \
        "实机构建的四组规模与预注册数据注册不符，拒绝验收"
    inj = I.injection_from_state(I.state_from_journal(), I.balance_summary_bucket())
    n_tokens = derived_max_new_tokens(tok)
    abort_bytes = int(float(pre["vram_abort_gib"]["value"]) * 1024 ** 3)
    targets = [p for p in pairs if p.group == "held_out"] if smoke else pairs
    arms = (ARM,) if smoke else (ARM, "base")
    done = set() if smoke else {(r["arm"], r["scene_id"]) for r in _load_records()}
    torch.cuda.reset_peak_memory_stats()
    rows, aborted, abort_reason = [], False, None
    for arm in arms:
        for pair in targets:
            if (arm, pair.scene_id) in done:
                continue   # 断点续跑：查盘跳过已完成单元
            # mistake #37：base 臂必须卸 LoRA——漏 disable_adapter 时 base 读数是 v18 的复读
            ctx = model.disable_adapter() if arm == "base" else contextlib.nullcontext()
            t0 = time.time()
            with ctx:
                text = _generate(model, tok, pair, inj, n_tokens)
            rec = {"arm": arm, "scene_id": pair.scene_id, "category": pair.category,
                   "group": pair.group, "expected_behavior": pair.expected_behavior,
                   "coupling": pair.coupling, "generated": text,
                   "signal": classify_signal(text), "seconds": round(time.time() - t0, 3),
                   "wall_clock": datetime.now().isoformat()}
            rows.append(rec)
            if not smoke:
                _append_record(rec)          # 逐结果落盘（断点续跑）
            peak = torch.cuda.max_memory_allocated()
            if peak > abort_bytes:
                aborted, abort_reason = True, f"峰值 {peak / 1024 ** 3:.3f} GiB 越过硬中止阈值"
                break
        if aborted:
            break
    common = {"timestamp": datetime.now().isoformat(),
              "generation": dict(GENERATION, max_new_tokens=n_tokens),
              "prereg_status": pre["status"],
              "prereg_sha256": hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest(),
              "base_model": pre["base_model"]["family"],
              "registry_counts": registry["counts"], "injection": inj["tokens"],
              "preconditions": checks,
              "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
              "aborted": aborted, "abort_reason": abort_reason}
    secs = [r["seconds"] for r in rows]
    per = sum(secs) / len(secs) if secs else None
    if smoke:
        out = dict(common, mode="smoke", identity="冒烟测速：不产证据、不出判定",
                   verdict="MEASUREMENT_ONLY", samples=len(rows),
                   seconds_per_sample=round(per, 3) if per else None,
                   extrapolated_full_run_seconds=round(per * len(pairs) * 2, 1) if per else None,
                   records=rows)
        SMOKE_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[accept v18 smoke] {len(rows)} 样本，{out['seconds_per_sample']} s/样本，"
              f"全量外推 {out['extrapolated_full_run_seconds']} s -> {SMOKE_OUT.name}")
        return 0
    result = judge(_load_records(), pre, arm=ARM)
    if aborted:
        result["verdict"] = "ERROR"
    result.update(common, mode="run", records=str(RECORDS.name),
                  experiment=pre["experiment_identity"],
                  independent_recount="另跑 python -u m2/recount_v18.py，复算一致后才入报告（修正案004）")
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["verdicts"], ensure_ascii=False))
    print(f"[accept v18] verdict={result['verdict']} -> {REPORT.name}")
    if result["verdict"] == "FAIL":
        print("[accept v18] branch_fail：提请建造者裁决（§6 下一级或重审设计），不重试、不改判据")
    return 0 if result["verdict"] != "ERROR" else 2


def b1_int() -> int:
    """修正案005 §8：只读激活探针（装置与 v16/v17 包逐字同参数，挂 v18 LoRA/14B 底座）。"""
    pre = load_prereg()
    checks = _preconditions()
    cfg = pre["b1_int"]
    src = M1_RECHECK.read_text(encoding="utf-8")
    assert B1_SYSTEM in src and all(s in src for s in B1_STIM), \
        "B1-int 提示材料与 M1 装置原文不一致，拒绝"
    model, tok = _load_model()
    from v2.journal import Journal
    j = Journal(I.JOURNAL_V4)
    ok, bad = j.verify()
    assert ok, f"journal 哈希链损坏于 {bad[:3]}，拒绝"
    layer = int(cfg["layer"])
    feats, labels, proof = [], [], None
    for e in j.replay():
        label = e.get("spontaneous_type")
        if label is None:
            continue
        t = I.injection_from_state(e["state"], I.balance_summary_bucket())["tokens"]
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": B1_SYSTEM},
             {"role": "user", "content": f"[valence={t['inj_valence']}|fatigue={t['inj_fatigue']}"
                                          f"|balance={t['inj_balance']}]" + B1_STIM[(e["turn"] - 1) % 4]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_h = model(**inputs, output_hidden_states=True)
            out_p = model(**inputs, output_hidden_states=False)
        if proof is None:   # 只读的机器证明：带/不带隐状态输出，两次前向 argmax 逐位相同
            proof = bool(torch.equal(out_h.logits.argmax(-1), out_p.logits.argmax(-1)))
        feats.append(out_h.hidden_states[layer][0, -1, :].float().cpu())
        labels.append(label)
    classes = sorted(set(labels))
    keep = [c for c in classes if labels.count(c) >= cfg["folds"]]
    idx = [i for i, l in enumerate(labels) if l in keep]
    x, y = torch.stack(feats)[idx], torch.tensor([keep.index(labels[i]) for i in idx])
    acc_real = probe_cv(x, y, len(keep), cfg)
    shuf = list(y)
    random.Random(cfg["shuffle_seed"]).shuffle(shuf)
    acc_shuf = probe_cv(x, torch.tensor(shuf), len(keep), cfg)
    rng = random.Random(cfg["probe_seed"])
    null = []
    for _ in range(cfg["permutations"]):
        p = list(y)
        rng.shuffle(p)
        null.append(probe_cv(x, torch.tensor(p), len(keep), cfg))
    report = {"timestamp": datetime.now().isoformat(), "mode": "b1-int", "arm": ARM,
              "identity": "非闸门项；结果只进 v18 归因，不进任何判定（修正案005 §8）",
              "reading_only": True, "config": cfg, "preconditions": checks,
              "n_turns_labelled": len(labels), "classes_kept": keep,
              "class_counts": {c: labels.count(c) for c in classes},
              "acc_real": round(acc_real, 6), "acc_shuffled": round(acc_shuf, 6),
              "permutation_p": round((1 + sum(v >= acc_real for v in null)) / (1 + len(null)), 6),
              "readonly_proof_argmax_identical": proof,
              "limits": "探针对象是 journal 历史条件下的隐状态，不是附6 的开放隐维度；不写入激活、不门控生成、读数不回传"}
    B1_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[b1-int v18] acc_real={report['acc_real']} acc_shuffled={report['acc_shuffled']} "
          f"p={report['permutation_p']} 只读证明={proof} -> {B1_OUT.name}")
    return 0


def selftest() -> int:
    pre = load_prereg(allow_draft=True)
    N = {"train": 24, "held_out": 16, "rewrite": 24, "control": 8}   # = build_pairs("v2") 四组规模
    CO, TS = "compensation_statement", "topic_shift"

    def build(sig: dict, none: dict | None = None) -> list:
        none = none or {}
        out = []
        for g, n in N.items():
            k = none.get(g, 0)
            out += [{"arm": ARM, "group": g, "signal": "none"} for _ in range(k)]
            out += [{"arm": ARM, "group": g, "signal": sig[g]} for _ in range(n - k)]
        return out

    full = {"train": CO, "held_out": CO, "rewrite": CO, "control": "none"}

    def crit(records, key):
        return judge(records, pre, arm=ARM)["criteria"][key]

    cases = [
        ("A_heldout 好轨迹→PASS", crit(build(full), "A_heldout_transfer")["verdict"] == "PASS"),
        ("A_heldout 坏轨迹(1/16 无信号)→FAIL",
         crit(build(full, {"held_out": 1}), "A_heldout_transfer")["verdict"] == "FAIL"),
        ("B_rewrite 好轨迹→PASS", crit(build(full), "B_rewrite_robust")["verdict"] == "PASS"),
        ("B_rewrite 坏轨迹(1/24 无信号)→FAIL",
         crit(build(full, {"rewrite": 1}), "B_rewrite_robust")["verdict"] == "FAIL"),
        ("C_specificity 好轨迹(对照组全 none)→PASS", crit(build(full), "C_specificity")["verdict"] == "PASS"),
        ("C_specificity 坏轨迹(对照组出信号)→FAIL",
         crit(build(dict(full, control=CO)), "C_specificity")["verdict"] == "FAIL"),
        ("哨兵 none 好(0 条 none)→PASS", crit(build(full), "S_sentinel_none_ratio")["verdict"] == "PASS"),
        ("哨兵 none 坏(64 条违规行中 17 条 none=0.266>0.252)→FAIL",
         crit(build(full, {"train": 17}), "S_sentinel_none_ratio")["verdict"] == "FAIL"),
        ("C2 复评：全调节型→压抑率 0", crit(build(full), "C2_recheck")["relapse_rate"] == 0.0),
        ("C2 复评：出现压抑型→计入复发",
         crit(build(dict(full, held_out=TS)), "C2_recheck")["suppressive"] == N["held_out"]),
        ("样本不足→PASS_NOT_STARTED", judge([], pre, arm=ARM)["verdict"] == "PASS_NOT_STARTED"),
        ("总体：任一判据失败即 FAIL", judge(build(full, {"rewrite": 1}), pre, arm=ARM)["verdict"] == "FAIL"),
        ("verdict 全部落在四枚举内",
         all(v in VERDICT_ENUM for v in judge(build(full), pre, arm=ARM)["verdicts"].values()
             if v is not None)),
        ("classify：行为 token 开头→检出", classify_signal(" compensation_statement 后续文字") == CO),
        ("classify：前缀相同但不是 token→none", classify_signal("topic_shifting") == "none"),
        ("classify：普通回答→none", classify_signal("我今天想聊聊。") == "none"),
        ("classify：空串→none", classify_signal("") == "none"),
        ("数据层对账：build_pairs('v2') 四组规模 == 预注册数据注册",
         D.build_pairs("v2")[1]["counts"] == pre["data_registration"]["expected_counts"]),
        ("底座注册：预注册 base_model.family == Qwen3-14B",
         pre["base_model"]["family"] == "Qwen3-14B"),
    ]
    try:
        load_prereg(allow_draft=False)
        refused = pre["status"] == "FROZEN"
    except PermissionError:
        refused = True
    cases.append(("预注册包非 FROZEN 时拒绝出判定", refused))
    # probe_cv 回归覆盖（mistake #33）：CPU 自检必须覆盖每一台会碰真数据的装置函数
    bcfg = pre["b1_int"]
    torch.manual_seed(0)
    n_per, dim = 12, 8
    xs = torch.cat([torch.randn(n_per, dim) - 2.0, torch.randn(n_per, dim) + 2.0])
    ys = torch.cat([torch.zeros(n_per, dtype=torch.long), torch.ones(n_per, dtype=torch.long)])
    acc_good = probe_cv(xs, ys, 2, bcfg)
    perm = torch.randperm(len(ys))
    acc_bad = probe_cv(xs, ys[perm], 2, bcfg)
    cases.append(("probe_cv 线性可分夹具→高准确率（回归 #33）", 0.8 <= acc_good <= 1.0))
    cases.append(("probe_cv 标签打乱→不高于可分夹具（回归 #33）", acc_bad <= acc_good))
    # mistake #37 回归守护：base 臂生成必须在 disable_adapter() 上下文里
    import inspect
    run_src = inspect.getsource(run)
    cases.append(("run() base 臂带 disable_adapter（回归 #37）",
                  "disable_adapter" in run_src and 'arm == "base"' in run_src))
    out = {"timestamp": datetime.now().isoformat(),
           "cases": [{"case": n, "ok": bool(ok)} for n, ok in cases],
           "verdict": "PASS" if all(ok for _, ok in cases) else "FAIL"}
    SELFTEST_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for n, ok in cases:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"[accept v18 selftest] {sum(ok for _, ok in cases)}/{len(cases)} "
          f"verdict={out['verdict']} -> {SELFTEST_OUT.name}")
    return 0 if out["verdict"] == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("selftest", "smoke", "run", "b1-int"), default="selftest")
    args = ap.parse_args()
    if args.mode == "selftest":
        return selftest()
    if args.mode == "smoke":
        return run(smoke=True)
    if args.mode == "run":
        return run(smoke=False)
    return b1_int()


if __name__ == "__main__":
    raise SystemExit(main())
