# -*- coding: utf-8 -*-
"""案卷 CPU 自检：逐项打印 PASS/FAIL，总 verdict 写入 docket/selftest_docket.json。

覆盖：(a) 好链/篡改/删中间条；(b) 反射检查无 update/delete/edit 公开成员；
(c) 父进程 kill 子进程后恢复重建；(d) append 拒绝非法 kind / 缺 evidence；
(e) gate 四条单测；(f) py_compile。临时文件全部在 tempfile.TemporaryDirectory()。
"""
import hashlib
import json
import py_compile
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

import docket as docket_pkg  # noqa: E402
import docket.docket as docket_mod  # noqa: E402
import docket.gate as gate_mod  # noqa: E402
from docket import ChainError, Docket, SchemaViolation, require  # noqa: E402

RESULT_PATH = HERE / "selftest_docket.json"
KINDS = ["probe_intent", "probe_weight", "operator_open_entry", "operator_correction"]

checks = []


def record(name, ok, detail=""):
    verdict = "PASS" if ok else "FAIL"
    checks.append({"name": name, "verdict": verdict, "detail": str(detail)[:300]})
    print(f"[{verdict}] {name} {detail if not ok else ''}".rstrip())


def run(name, fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": name, "verdict": "ERROR", "detail": traceback.format_exc()[-600:]})
        print(f"[ERROR] {name} {exc!r}")


def _open_body(i):
    return {"statement": f"open-{i}", "evidence": f"conv:session-{i}"}


def _write_entries(path, n):
    d = Docket(path)
    for i in range(1, n + 1):
        d.append("operator_open_entry", _open_body(i))
    return d


# (a) 好链 / 篡改 / 删中间条
def test_chain():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "docket.jsonl"
        d = _write_entries(path, 5)
        ok, bad = d.verify_chain()
        record("a1 好链 verify_chain 为 True", ok and bad == [], f"ok={ok} bad={bad}")
        record("a1' replay 返回 5 条且等于 read_all", d.replay() == d.read_all() and len(d.replay()) == 5)

        # 篡改第 3 条 body
        lines = path.read_text(encoding="utf-8").splitlines()
        e = json.loads(lines[2])
        e["body"]["statement"] = "tampered"
        lines[2] = json.dumps(e, ensure_ascii=False)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ok, bad = d.verify_chain()
        record("a2 篡改第 3 条后为 False 且定位 3", (not ok) and bad and bad[0] == 3, f"ok={ok} bad={bad}")
        try:
            d.replay()
            raised = False
        except ChainError:
            raised = True
        record("a2' 篡改后 replay 抛 ChainError", raised)
        try:
            d.append("operator_open_entry", _open_body(6))
            refused = False
        except ChainError:
            refused = True
        record("a2'' 篡改后 append 拒绝追加", refused)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "docket.jsonl"
        d = _write_entries(path, 5)
        lines = path.read_text(encoding="utf-8").splitlines()
        del lines[2]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ok, bad = d.verify_chain()
        record("a3 删除中间第 3 条后为 False", (not ok) and 3 in bad, f"ok={ok} bad={bad}")


# (b) 反射检查
def test_reflection():
    bad_words = ("update", "delete", "edit")
    hits = []
    for mod in (docket_pkg, docket_mod, gate_mod):
        for n in dir(mod):
            if not n.startswith("_") and any(k in n.lower() for k in bad_words):
                hits.append(f"{mod.__name__}.{n}")
    for cls in (Docket, docket_mod.DocketError, docket_mod.SchemaViolation, docket_mod.ChainError):
        for n in dir(cls):
            if not n.startswith("_") and any(k in n.lower() for k in bad_words):
                hits.append(f"{cls.__name__}.{n}")
    record("b 反射：模块与类无 update/delete/edit 公开成员", not hits, hits)
    schema = docket_mod.load_schema()
    record("b' schema 恰含四种 kind", sorted(schema["kinds"]) == sorted(KINDS), sorted(schema["kinds"]))


# (c) 恢复重建：父进程 kill 子进程
CHILD_CODE = r'''
import sys, time
from docket import Docket
path, n = sys.argv[1], int(sys.argv[2])
d = Docket(path)
for i in range(1, n):            # 先写满 n-1 条已提交条目
    d.append("operator_open_entry", {"statement": f"open-{i}", "evidence": f"conv:session-{i}"})
    print(f"WROTE {i}", flush=True)
with open(path, "ab") as f:      # 第 n 条只写半行（未提交），然后挂起等父进程 kill
    f.write(('{"seq":%d,"ts":"2026-01-01' % n).encode("utf-8"))
    f.flush()
print("ARMED", flush=True)
time.sleep(60)
'''


def test_recovery():
    n = 5
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "docket.jsonl"
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", "-c", CHILD_CODE, str(path), str(n)],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        )
        armed = False
        for line in proc.stdout:
            if line.strip() == "ARMED":
                armed = True
                break
        proc.kill()
        proc.wait(timeout=10)
        record("c1 子进程写满 n-1 条并进入第 n 条写入中", armed)
        before = Docket(path).read_all()
        ok, bad = Docket(path).verify_chain()
        record("c2 kill 后半行被识别：verify_chain False 且坏位 = n",
               len(before) == n - 1 and (not ok) and bad == [n], f"len={len(before)} bad={bad}")
        d = Docket(path)
        partial = d.partial_path
        record("c2' 截断前 .partial.log 尚不存在", not partial.exists())
        entry = d.append("operator_open_entry", _open_body(n))
        record("c3 续写第 n 条成功", entry["seq"] == n and entry["prev_hash"] == before[-1]["hash"])
        # 半行留痕：.partial.log 存在、只追加，且含被截去的半行原样内容
        partial_lines = partial.read_text(encoding="utf-8").splitlines()
        records = [json.loads(l) for l in partial_lines]
        record("c3' 续写时半行被保全到 .partial.log（含原样字节与文件名）",
               len(records) == 1 and records[0]["file"] == path.name
               and bytes.fromhex(records[0]["bytes_hex"]) == ('{"seq":%d,"ts":"2026-01-01' % n).encode("utf-8")
               and abs(datetime.fromisoformat(records[0]["ts"]) - datetime.now(timezone.utc)).total_seconds() < 60,
               records)
        recorded = partial.read_bytes()
        entry2 = d.append("operator_open_entry", _open_body(n + 1))
        record("c3'' 正常续写不改写 .partial.log", partial.read_bytes() == recorded)
        after = d.replay()
        expected = before + [entry, entry2]
        record("c4 replay 与事前预期一致，第 n-1 条未被抹除",
               after == expected and after[n - 2]["body"]["statement"] == f"open-{n - 1}",
               f"len={len(after)}")
        record("c5 恢复后 verify_chain 为 True", d.verify_chain() == (True, []))


# (d) append 拒绝
def test_append_refuse():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "docket.jsonl"
        d = Docket(path)
        try:
            d.append("her_reading", {"evidence": "x"})
            refused = False
        except SchemaViolation:
            refused = True
        record("d1 kind 不在 schema 时 append 抛异常", refused)
        try:
            d.append("operator_open_entry", {"statement": "x"})
            refused = False
        except SchemaViolation:
            refused = True
        record("d2 body 缺 evidence 时 append 抛异常", refused)
        record("d3 被拒后文件未创建", not path.exists())
        try:
            d.append("probe_weight", {"probe_id": "p1", "harm_authenticity_if_noticed": "maybe", "evidence": "x"})
            refused = False
        except SchemaViolation:
            refused = True
        record("d4 枚举外的权重值被拒", refused)
        e = d.append("operator_open_entry", _open_body(1))
        record("d5 合法条目写入 seq=1 且 ts 为真实时间", e["seq"] == 1 and e["prev_hash"] == "0" * 64
               and abs(datetime.fromisoformat(e["ts"]) - datetime.now(timezone.utc)).total_seconds() < 60)


# (e) gate 四条单测
def _raw_append(path, kind, body):
    """绕过 schema 直接写一条链上合法条目，用于构造“缺 prereg_hash”的案卷。"""
    entries = Docket(path).read_all()
    entry = {"seq": len(entries) + 1, "ts": datetime.now(timezone.utc).isoformat(),
             "kind": kind, "body": body, "prev_hash": entries[-1]["hash"] if entries else "0" * 64}
    entry["hash"] = docket_mod.entry_hash(entry)
    with open(path, "ab") as f:
        f.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))


def _write_prereg(tmp, status, sidecar_hash=None, name="prereg"):
    pkg = Path(tmp) / f"{name}.json"
    pkg.write_text(json.dumps({"status": status, "probe_id": "p1"}), encoding="utf-8")
    digest = hashlib.sha256(pkg.read_bytes()).hexdigest()
    Path(tmp).joinpath(pkg.name + ".sha256").write_text(
        f"{sidecar_hash or digest}  {pkg.name}\n", encoding="utf-8")
    return pkg, digest


def test_gate():
    with tempfile.TemporaryDirectory() as tmp:
        pkg, digest = _write_prereg(tmp, "FROZEN")
        empty = Path(tmp) / "empty.jsonl"
        try:
            require("p1", empty, pkg)
            denied = False
        except PermissionError:
            denied = True
        record("e1 无 probe_intent → PermissionError", denied)

        no_hash = Path(tmp) / "no_hash.jsonl"
        _raw_append(no_hash, "probe_intent", {"probe_id": "p1", "motive": "m", "expected_reading": "r",
                                              "her_known_state": "s", "evidence": "conv:1"})
        try:
            require("p1", no_hash, pkg)
            denied = False
        except PermissionError:
            denied = True
        record("e2 probe_intent 缺 prereg_hash → PermissionError", denied)

        full = Path(tmp) / "full.jsonl"
        Docket(full).append("probe_intent", {
            "probe_id": "p1", "motive": "看她对未承诺事项的第一反应", "expected_reading": "延迟回答、不主动承诺",
            "her_known_state": "已被告知本周只做记录", "prereg_hash": digest, "evidence": "conv:gate-test"})
        draft, _ = _write_prereg(tmp, "DRAFT", name="draft")
        try:
            require("p1", full, draft)
            denied = False
        except PermissionError:
            denied = True
        record("e3a status 不是 FROZEN → PermissionError", denied)

        bad, _ = _write_prereg(tmp, "FROZEN", sidecar_hash="f" * 64, name="bad")
        try:
            require("p1", full, bad)
            denied = False
        except PermissionError:
            denied = True
        record("e3b 侧车哈希不符 → PermissionError", denied)

        noside = Path(tmp) / "noside.json"
        noside.write_text(json.dumps({"status": "FROZEN"}), encoding="utf-8")
        try:
            require("p1", full, noside)
            denied = False
        except PermissionError:
            denied = True
        record("e3c 缺侧车文件 → PermissionError", denied)

        info = require("p1", full, pkg)
        record("e4 三者齐备 → 放行并返回说明", info["status"] == "FROZEN" and info["prereg_file_sha256"] == digest
               and info["prereg_hash"] == digest and info["intent_seq"] == 1, info)


# (f) py_compile
def test_compile():
    with tempfile.TemporaryDirectory() as tmp:
        for i, py in enumerate(sorted(HERE.glob("*.py"))):
            py_compile.compile(str(py), cfile=str(Path(tmp) / f"{i}.pyc"), doraise=True)
        record("f py_compile 全部通过", True, [p.name for p in sorted(HERE.glob("*.py"))])


def main() -> int:
    print(f"docket selftest  root={ROOT}  python={sys.version.split()[0]}")
    run("a 链校验", test_chain)
    run("b 反射", test_reflection)
    run("c 恢复重建", test_recovery)
    run("d append 拒绝", test_append_refuse)
    run("e gate", test_gate)
    run("f py_compile", test_compile)
    verdicts = [c["verdict"] for c in checks]
    overall = "ERROR" if "ERROR" in verdicts else ("FAIL" if "FAIL" in verdicts else "PASS")
    print(f"verdict: {overall}  ({verdicts.count('PASS')} PASS / {verdicts.count('FAIL')} FAIL / {verdicts.count('ERROR')} ERROR)")
    RESULT_PATH.write_text(json.dumps({
        "verdict": overall,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checks": checks,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
