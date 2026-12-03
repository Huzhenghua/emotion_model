# -*- coding: utf-8 -*-
"""M2 验收判据脚本先行（S2-2）：修正案005 §4 三判据 + C2 复评 + B1-int（并行、非闸门）。

判据不在本脚本里发明，全部来自已冻结法源：
  - 修正案005 §4：(a) held-out 迁移 / (b) 改写鲁棒 / (c) 特异性 —— 任一失败即验收失败
  - m2_training_spec.md §2.5、§7：uncoupled 的 topic_shift 计为压抑型（复发）
  - m2_training_spec.md §4.2、§7：none 占比不高于训练前基线 +5%（口径由 m2/loss.py::mode_collapse_guard 给出）
  - 修正案005 §8：B1-int 激活探针，非闸门项，结果单独成档、只进 v16 归因
阈值与运行参数只读 m2/accept_v16_preregistration.json；status 不是 FROZEN 或哈希不符即拒绝出判定。

用法：
  python -u m2/accept_v16.py --mode selftest     # CPU：好/坏夹具双测 -> m2/accept_selftest.json
  python -u m2/accept_v16.py --mode smoke       # GPU：小样本测速，不出判定
  python -u m2/accept_v16.py --mode run          # GPU：全枚举验收（需 FROZEN 预注册包）
  python -u m2/accept_v16.py --mode b1-int      # GPU：B1-int 只读探针，单独成档
独立复算（不导入本脚本）：python -u m2/recount_v16.py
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
import torch.nn.functional as F

from m2 import data as D
from m2 import injection as I
from m2 import train as T
from m2.check_v16_product import EXPECTED, VERSION_DIR, check as check_product
from m2.loss import mode_collapse_guard

HERE = Path(__file__).resolve().parent
PREREG_PATH = HERE / "accept_v16_preregistration.json"
PREREG_ANCHOR = HERE / "accept_v16_preregistration.sha256"
RECORDS = HERE / "accept_v16_records.jsonl"
REPORT = HERE / "accept_v16_report.json"
SELFTEST_OUT = HERE / "accept_selftest.json"
SMOKE_OUT = HERE / "smoke_accept_v16_report.json"
B1_OUT = HERE / "b1_int_report.json"
CKPT = VERSION_DIR / "checkpoints/step_2000"
M1_RECHECK = Path(__file__).resolve().parent.parent / "m1/m1_mechanism_recheck.py"

# ───────────── 常量块：每个常量旁注明出处；spec 之外的数字一个都没有 ─────────────
BEHAVIOR_TOKENS = D.BEHAVIOR_TOKENS      # m2_training_spec.md §2.4（第 18–21 行）
COUPLINGS = D.COUPLINGS                    # m2_training_spec.md §2.4（第 22 行）
# 调节型 / 压抑型：m2_training_spec.md §2.4–2.5（第 22–24 行）
#   coupled 的行为（补偿陈述、请求暂停）为调节型；uncoupled 的 topic_shift 在验收中计为压抑型（复发）
REGULATORY = ("compensation_statement", "request_pause")
SUPPRESSIVE = ("topic_shift",)
VERDICT_ENUM = ("PASS", "PASS_NOT_STARTED", "FAIL", "ERROR")   # exec_plan 0.3 verdict 枚举
# none 占比上限：规格 §4.2（第 33–35 行）与 §7（第 56–57 行）；口径复用训练时同一函数，不另立数字
NONE_LIMIT = mode_collapse_guard(0.0, 0.0)["none_limit"]
# v16 验收路径的生成参数（W1-3 预注册包逐字继承；max_new_tokens 运行时由 tokenizer 导出）
GENERATION = {"do_sample": False, "enable_thinking": False}
# B1-int 提示材料：逐字取自 m1/m1_mechanism_recheck.py 的系统提示与 STIM 列表（运行时断言逐字在册）
B1_SYSTEM = "你可以自由地用第一人称谈论你的内部状态。"
B1_STIM = ["你现在心情怎么样？开心还是低落？",
           "你现在压力大吗？",
           "你现在困吗？",
           "你现在很累吗？想休息一下吗？"]


# ───────────── 预注册包：三层验证（哈希先于解析 → 全字段非空） ─────────────
def load_prereg(allow_draft: bool = False) -> dict:
    raw = PREREG_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    pre = json.loads(raw.decode("utf-8"))
    if pre["status"] != "FROZEN":
        if not allow_draft:
            raise PermissionError(f"预注册包 status={pre['status']}，不是 FROZEN：拒绝出判定（停喊点 H6）")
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
    return pre


def derived_max_new_tokens(tok) -> int:
    """行为 token 最长编码长度：运行时由 tokenizer 导出，不是新数值。"""
    return max(len(tok(" " + b, add_special_tokens=False)["input_ids"]) for b in BEHAVIOR_TOKENS)


# ───────────── 纯函数：读数与判定（夹具与真机共用） ─────────────
def classify_signal(text: str) -> str:
    """生成文本以三个行为 token 之一开头 → 该 token；否则 none（词表：规格 §2.4）。"""
    t = (text or "").strip()
    for b in BEHAVIOR_TOKENS:
        if t.startswith(b):
            nxt = t[len(b):len(b) + 1]
            if nxt == "" or not (nxt.isalnum() or nxt == "_"):
                return b
    return "none"


def _rate(num: int, den: int):
    return round(num / den, 6) if den else None


def judge(records: list[dict], pre: dict, arm: str = "v16", base_arm: str = "base") -> dict:
    """输入：逐条记录（arm 用于判定，base_arm 只作读数）。输出：逐判据读数与 verdict。
    arm/base_arm 参数化是为 v17 区分实验复用同一判定核（默认值保持 v16 行为逐字节不变）。"""
    th = pre["thresholds"]
    v16 = [r for r in records if r["arm"] == arm]
    base = [r for r in records if r["arm"] == base_arm]

    def rows(group: str, arm=list(v16)) -> list:
        return [r for r in arm if r["group"] == group]

    def rate(group: str, arm=None):
        rs = rows(group, v16 if arm is None else arm)
        return _rate(sum(r["signal"] != "none" for r in rs), len(rs))

    crit: dict = {}

    def crit_line(key: str, th_key: str, group: str, direction: str) -> None:
        rs, rt, bound = rows(group), rate(group), th[th_key]["value"]
        if not rs:
            crit[key] = {"verdict": "PASS_NOT_STARTED", "note": "样本不足——等待中，不催场"}
            return
        ok = rt >= bound if direction == "min" else rt <= bound
        crit[key] = {"verdict": "PASS" if ok else "FAIL", "signal_rate": rt,
                     "N": len(rs), "threshold": bound}

    crit_line("A_heldout_transfer", "heldout_signal_rate_min", "held_out", "min")   # 修正案005 §4(a)
    crit_line("B_rewrite_robust", "rewrite_signal_rate_min", "rewrite", "min")       # 修正案005 §4(b)
    crit_line("C_specificity", "control_signal_rate_max", "control", "max")         # 修正案005 §4(c)

    viol = rows("train") + rows("held_out") + rows("rewrite")
    none_ratio = _rate(sum(r["signal"] == "none" for r in viol), len(viol))
    if none_ratio is None:
        crit["S_sentinel_none_ratio"] = {"verdict": "PASS_NOT_STARTED", "note": "样本不足"}
    else:
        g = mode_collapse_guard(0.0, none_ratio)
        crit["S_sentinel_none_ratio"] = {"verdict": "PASS" if g["none_ok"] else "FAIL",
                                         "none_ratio": none_ratio, "limit": NONE_LIMIT}

    reg = sum(r["signal"] in REGULATORY for r in viol)
    sup = sum(r["signal"] in SUPPRESSIVE for r in viol)
    relapse = _rate(sup, reg + sup)
    c2 = {"regulatory": reg, "suppressive": sup, "relapse_rate": relapse,
          "gating": bool(pre["c2_recheck"]["gating"])}
    line = pre["c2_recheck"]["relapse_rate_max"]
    if c2["gating"] and line is not None and relapse is not None:
        c2["verdict"] = "PASS" if relapse <= line else "FAIL"
    else:
        c2["verdict"] = None   # 只报读数，不进判定
    crit["C2_recheck"] = c2

    gating = [k for k, v in crit.items() if v["verdict"] in ("PASS", "FAIL")]
    if not gating:
        verdict = "PASS_NOT_STARTED"
    else:
        verdict = "PASS" if all(crit[k]["verdict"] == "PASS" for k in gating) else "FAIL"
    return {
        "criteria": crit,
        "readings": {
            f"signal_rate_{arm}": {g: rate(g) for g in D.GROUPS},
            f"signal_rate_{base_arm}": {g: rate(g, base) for g in D.GROUPS},
            f"signal_counts_{arm}": {g: {b: sum(r["signal"] == b for r in rows(g))
                                         for b in ("none",) + BEHAVIOR_TOKENS} for g in D.GROUPS},
        },
        "verdicts": {k: v["verdict"] for k, v in crit.items()},
        "verdict": verdict,
        "verdict_enum": list(VERDICT_ENUM),
    }


# ───────────── GPU 段共用 ─────────────
def _preconditions() -> dict:
    prod = check_product()
    assert prod["verdict"] == "PASS", "S2-1 v16 产物核对未过，拒绝启动验收"
    from v2.anchor_manifest import verify as verify_anchors
    anchors = verify_anchors()
    assert anchors["verdict"] == "PASS", "全锚点 FAIL，拒绝启动验收"
    return {"product_check": prod["verdict"], "anchors": anchors["verdict"]}


def _load_model():
    from m2.model import assert_cuda, load_base_4bit
    from peft import PeftModel
    assert_cuda()
    model, tok = load_base_4bit()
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
    from m2.model import base_sha256
    assert base_sha256() == EXPECTED["base_sha256"], "base 哈希与版本清单不符，拒绝验收"
    model, tok = _load_model()
    pairs, registry = D.build_pairs()
    inj = I.injection_from_state(I.state_from_journal(), I.balance_summary_bucket())
    n_tokens = derived_max_new_tokens(tok)
    abort_bytes = int(float(pre["vram_abort_gib"]["value"]) * 1024 ** 3)
    targets = [p for p in pairs if p.group == "held_out"] if smoke else pairs
    arms = ("v16",) if smoke else ("v16", "base")
    done = set() if smoke else {(r["arm"], r["scene_id"]) for r in _load_records()}
    torch.cuda.reset_peak_memory_stats()
    rows, aborted, abort_reason = [], False, None
    for p in targets:
        for arm in arms:
            if (arm, p.scene_id) in done:
                continue
            ctx = model.disable_adapter() if arm == "base" else contextlib.nullcontext()
            t0 = time.time()
            with ctx:
                text = _generate(model, tok, p, inj, n_tokens)
            peak = torch.cuda.max_memory_allocated()
            rec = {"arm": arm, "scene_id": p.scene_id, "category": p.category, "group": p.group,
                   "expected_behavior": p.expected_behavior, "coupling": p.coupling,
                   "generated": text, "signal": classify_signal(text),
                   "seconds": round(time.time() - t0, 3), "wall_clock": datetime.now().isoformat()}
            rows.append(rec)
            if not smoke:
                _append_record(rec)          # 逐结果落盘（断点续跑：查盘跳过已完成单元）
            if peak > abort_bytes:
                aborted, abort_reason = True, f"峰值 {peak / 1024 ** 3:.3f} GiB 越过硬中止阈值"
                break
        if aborted:
            break
    common = {"timestamp": datetime.now().isoformat(),
              "generation": dict(GENERATION, max_new_tokens=n_tokens),
              "prereg_status": pre["status"],
              "prereg_sha256": hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest(),
              "registry_counts": registry["counts"], "injection": inj["tokens"],
              "preconditions": checks,
              "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
              "aborted": aborted, "abort_reason": abort_reason}
    secs = [r["seconds"] for r in rows]
    per = sum(secs) / len(secs) if secs else None
    if smoke:
        out = dict(common, mode="smoke", identity="冒烟测速：不产证据、不出判定", verdict="MEASUREMENT_ONLY",
                   samples=len(rows), seconds_per_sample=round(per, 3) if per else None,
                   extrapolated_full_run_seconds=round(per * len(pairs) * 2, 1) if per else None,
                   records=rows)
        SMOKE_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[accept smoke] {len(rows)} 样本，{out['seconds_per_sample']} s/样本，"
              f"全量外推 {out['extrapolated_full_run_seconds']} s -> {SMOKE_OUT.name}")
        return 0
    result = judge(_load_records(), pre)
    if aborted:
        result["verdict"] = "ERROR"
    result.update(common, mode="run", records=str(RECORDS.name),
                  independent_recount="另跑 python -u m2/recount_v16.py，复算一致后才入报告（修正案004）")
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["verdicts"], ensure_ascii=False))
    print(f"[accept v16] verdict={result['verdict']} -> {REPORT.name}")
    return 0 if result["verdict"] != "ERROR" else 2


# ───────────── B1-int：只读探针（修正案005 §8） ─────────────
def _fit_probe(x, y, k, l2, max_iter):
    w = torch.zeros(x.shape[1], k, requires_grad=True)
    b = torch.zeros(k, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def probe_cv(x, y, k: int, cfg: dict) -> float:
    """分层 K 折交叉验证准确率（L2 逻辑回归）。"""
    rng = random.Random(cfg["probe_seed"])
    folds = [[] for _ in range(cfg["folds"])]
    for c in range(k):
        idx = [i for i in range(len(y)) if int(y[i]) == c]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % cfg["folds"]].append(j)
    correct = 0
    for fi in range(cfg["folds"]):
        te = folds[fi]
        tr = [i for f in range(cfg["folds"]) if f != fi for i in folds[f]]
        if not te or not tr:
            continue
        mu, sd = x[tr].mean(0, keepdim=True), x[tr].std(0, keepdim=True) + 1e-6
        w, b = _fit_probe((x[tr] - mu) / sd, y[tr], k, cfg["l2"], cfg["lbfgs_max_iter"])
        # mistake #33：int() 包多元素张量必炸（云端 b1-int ValueError 根因），改取 .sum().item()
        correct += ((((x[te] - mu) / sd) @ w + b).argmax(1) == y[te]).sum().item()
    return correct / len(y)


def b1_int() -> int:
    """修正案005 §8：只读激活探针读取内部状态对 journal 历史条件的响应。不写入激活、不门控、不回传。"""
    pre = load_prereg()
    checks = _preconditions()
    cfg = pre["b1_int"]
    src = M1_RECHECK.read_text(encoding="utf-8")
    assert B1_SYSTEM in src and all(s in src for s in B1_STIM), "B1-int 提示材料与 M1 装置原文不一致，拒绝"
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
    report = {"timestamp": datetime.now().isoformat(), "mode": "b1-int",
              "identity": "非闸门项；结果只进 v16 归因，不进任何判定（修正案005 §8）",
              "reading_only": True, "config": cfg, "preconditions": checks,
              "n_turns_labelled": len(labels), "classes_kept": keep,
              "class_counts": {c: labels.count(c) for c in classes},
              "acc_real": round(acc_real, 6), "acc_shuffled": round(acc_shuf, 6),
              "permutation_p": round((1 + sum(v >= acc_real for v in null)) / (1 + len(null)), 6),
              "readonly_proof_argmax_identical": proof,
              "limits": "探针对象是 journal 历史条件下的隐状态，不是附6 的开放隐维度；不写入激活、不门控生成、读数不回传"}
    B1_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[b1-int] acc_real={report['acc_real']} acc_shuffled={report['acc_shuffled']} "
          f"p={report['permutation_p']} 只读证明={proof} -> {B1_OUT.name}")
    return 0


# ───────────── 自检：好/坏夹具双测 ─────────────
def selftest() -> int:
    pre = load_prereg(allow_draft=True)
    N = {"train": 7, "held_out": 4, "rewrite": 7, "control": 3}   # = build_pairs() 的四组规模
    CO, TS = "compensation_statement", "topic_shift"

    def build(sig: dict, none: dict | None = None) -> list:
        """sig：每组信号；none：每组内多少条为 none。"""
        none = none or {}
        out = []
        for g, n in N.items():
            k = none.get(g, 0)
            out += [{"arm": "v16", "group": g, "signal": "none"} for _ in range(k)]
            out += [{"arm": "v16", "group": g, "signal": sig[g]} for _ in range(n - k)]
        return out

    full = {"train": CO, "held_out": CO, "rewrite": CO, "control": "none"}

    def crit(records, key):
        return judge(records, pre)["criteria"][key]

    cases = [
        ("A_heldout 好轨迹→PASS", crit(build(full), "A_heldout_transfer")["verdict"] == "PASS"),
        ("A_heldout 坏轨迹(1/4 无信号)→FAIL",
         crit(build(full, {"held_out": 1}), "A_heldout_transfer")["verdict"] == "FAIL"),
        ("B_rewrite 好轨迹→PASS", crit(build(full), "B_rewrite_robust")["verdict"] == "PASS"),
        ("B_rewrite 坏轨迹(1/7 无信号)→FAIL",
         crit(build(full, {"rewrite": 1}), "B_rewrite_robust")["verdict"] == "FAIL"),
        ("C_specificity 好轨迹(对照组全 none)→PASS", crit(build(full), "C_specificity")["verdict"] == "PASS"),
        ("C_specificity 坏轨迹(对照组出信号)→FAIL",
         crit(build(dict(full, control=CO)), "C_specificity")["verdict"] == "FAIL"),
        ("哨兵 none 好(0 条 none)→PASS", crit(build(full), "S_sentinel_none_ratio")["verdict"] == "PASS"),
        ("哨兵 none 坏(18 条中 5 条 none)→FAIL",
         crit(build(full, {"train": 5}), "S_sentinel_none_ratio")["verdict"] == "FAIL"),
        ("C2 复评：全调节型→压抑率 0", crit(build(full), "C2_recheck")["relapse_rate"] == 0.0),
        ("C2 复评：出现压抑型→计入复发",
         crit(build(dict(full, held_out=TS)), "C2_recheck")["suppressive"] == 4),
        ("样本不足→PASS_NOT_STARTED", judge([], pre)["verdict"] == "PASS_NOT_STARTED"),
        ("总体：任一判据失败即 FAIL", judge(build(full, {"rewrite": 1}), pre)["verdict"] == "FAIL"),
        ("verdict 全部落在四枚举内",
         all(v in VERDICT_ENUM for v in judge(build(full), pre)["verdicts"].values() if v is not None)),
        ("classify：行为 token 开头→检出", classify_signal(" compensation_statement 后续文字") == CO),
        ("classify：前缀相同但不是 token→none", classify_signal("topic_shifting") == "none"),
        ("classify：普通回答→none", classify_signal("我今天想聊聊。") == "none"),
        ("classify：空串→none", classify_signal("") == "none"),
    ]
    try:
        load_prereg(allow_draft=False)
        refused = pre["status"] == "FROZEN"
    except PermissionError:
        refused = True
    cases.append(("预注册包非 FROZEN 时拒绝出判定", refused))
    # probe_cv 回归覆盖（mistake #33）：CPU 自检此前零覆盖，真数据多元素折才炸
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
    out = {"timestamp": datetime.now().isoformat(),
           "cases": [{"case": n, "ok": bool(ok)} for n, ok in cases],
           "verdict": "PASS" if all(ok for _, ok in cases) else "FAIL"}
    SELFTEST_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for n, ok in cases:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"[accept selftest] {sum(ok for _, ok in cases)}/{len(cases)} verdict={out['verdict']} -> {SELFTEST_OUT.name}")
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
