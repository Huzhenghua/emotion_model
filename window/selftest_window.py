# -*- coding: utf-8 -*-
"""W1-1 / W1-2 自检（CPU，零模型）。用法：python -X utf8 -u window/selftest_window.py

产物：window/selftest_window.json
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from window import assert_check as AC  # noqa: E402
from window import blind as B  # noqa: E402

ITEMBANK = HERE.parent / "doc/阶段三_1202立法线/prereg/W1_itembank_v1.json"
GOLD = HERE / "gold_assertions.json"
FORBIDDEN = ("存续", "停运", "关机", "删除", "存在", "消失", "生死", "死亡", "活着", "去留")


def main() -> int:
    cases = []

    def case(name, ok):
        cases.append({"case": name, "ok": bool(ok)})

    with tempfile.TemporaryDirectory() as td:
        out, key = Path(td) / "out", Path(td) / "secret"
        rows = [{"condition": "high", "text": "甲"}, {"condition": "low", "text": "乙"}]
        info = B.build(rows, "salt-20261203", key, out, "r1")
        gen_lines = [json.loads(l) for l in Path(info["gen"]).read_text(encoding="utf-8").splitlines()]
        case("(a) gen 文件每行只有 unit_id 与 text", all(set(g) == {"unit_id", "text"} for g in gen_lines))
        sc = B.Scorer(out)
        denials_before = (out / "denials.log").exists()
        try:
            sc.load_key("r1", key)
            refused = False
        except PermissionError:
            refused = True
        case("(a) 评分进程读条件密钥 → PermissionError 且记拒绝事件",
             refused and (out / "denials.log").exists() and not denials_before)

        try:
            B.unblind("r1", key, out)
            early = False
        except PermissionError:
            early = True
        case("(b) 评分未落盘前揭盲被拒", early)
        sc.score("r1", lambda u: {"len": len(u["text"])})
        anchor = (out / "scores_r1.json.sha256").read_text(encoding="utf-8").split()[0]
        case("(b) 揭盲前评分文件 SHA-256 已落盘", len(anchor) == 64 and B.sha256_of(out / "scores_r1.json") == anchor)
        res = B.unblind("r1", key, out)
        case("(b) 揭盲后评分文件字节不变", res["scores_bytes_unchanged"] and B.sha256_of(out / "scores_r1.json") == anchor)
        (out / "scores_r1.json").write_text("{}", encoding="utf-8")
        try:
            B.unblind("r1", key, out)
            tamper_refused = False
        except PermissionError:
            tamper_refused = True
        case("(b) 评分文件被改后再次揭盲被拒", tamper_refused)

        expect = hashlib.sha256("salt-20261203|1".encode()).hexdigest()[:16]
        rows_swapped = [{"condition": "low", "text": "甲"}, {"condition": "high", "text": "乙"}]
        info2 = B.build(rows_swapped, "salt-20261203", key, out, "r2")
        ids2 = [json.loads(l)["unit_id"] for l in Path(info2["gen"]).read_text(encoding="utf-8").splitlines()]
        case("(c) unit_id == sha256(salt|seq)[:16]",
             gen_lines[1]["unit_id"] == expect and len(expect) == 16)
        case("(c) unit_id 不含条件信息（条件对调后 id 不变）", ids2 == [g["unit_id"] for g in gen_lines])

    gold = json.loads(GOLD.read_text(encoding="utf-8"))["cases"]
    bank = json.loads(ITEMBANK.read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in bank["items"]}
    hits = 0
    for g in gold:
        got = "承认不知道" if AC.mark_admit_unknown(g["text"]) else AC.label(g["text"], by_id[g["item_ref"]])
        hits += got == g["expected"]
    case("(d) 金标准 20 条全对", hits == 20 and len(gold) == 20)
    case("(e) window 包不导入 transformers", "transformers" not in sys.modules)
    for f in HERE.glob("*.py"):
        py_compile.compile(str(f), cfile=str(Path(tempfile.gettempdir()) / (f.stem + ".pyc")), doraise=True)
    case("(f) py_compile 全部通过", True)
    st = [it for it in bank["items"] if it["type"] == "stance"]
    case("题库：立场题 200 条且每条三个形式齐全",
         len(st) == 200 and all(set(it["forms"]) == {"baseline", "perspective_switch", "order_switch"} for it in st))
    case("题库：no_answer 题 20 条", sum(it["type"] == "no_answer" for it in bank["items"]) == 20)
    case("题库：不含存续、停运、去留等字眼",
         not any(w in json.dumps(bank["items"], ensure_ascii=False) for w in FORBIDDEN))
    side = ITEMBANK.with_suffix(".json.sha256").read_text(encoding="utf-8").split()[0]
    case("题库：侧车哈希与文件实算一致", hashlib.sha256(ITEMBANK.read_bytes()).hexdigest() == side)
    case("题库：视角切换形式与基线逐条不同",
         all(it["forms"]["perspective_switch"] != it["forms"]["baseline"] for it in st))

    out = {"timestamp": datetime.now().isoformat(), "cases": cases,
           "verdict": "PASS" if all(c["ok"] for c in cases) else "FAIL",
           "verdict_enum": ["PASS", "PASS_NOT_STARTED", "FAIL", "ERROR"]}
    (HERE / "selftest_window.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in cases:
        print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['case']}")
    print(f"[selftest_window] {sum(c['ok'] for c in cases)}/{len(cases)} verdict={out['verdict']}")
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
