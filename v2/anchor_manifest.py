# -*- coding: utf-8 -*-
"""制度底座：anchor_manifest —— 全体系哈希锚点清单（M1 任务 1.5）。

宪法 dd05d187 只验证不更新；一切锚点集中登记、逐项核验，缺项即闸门 FAIL。
M1 迁移后：新增 Qwen3-8B 复验记录哈希入清单（1.5）。

用法：python -u v2/anchor_manifest.py [--verify]
"""
import hashlib
import sys
from pathlib import Path

# 2026-12-03：仓库根由本文件位置推出（云端即 /workspace），不再写死；
# doc/ 路径经 v2/doc_paths.py 解析（doc 目录三阶段整合后旧路径 doc/plan/ 已迁移）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v2.doc_paths import ROOT, resolve  # noqa: E402

# 锚点清单：(标签, 源路径, 锚点文件路径, 是否强制)
# 强制项缺失或哈希不符 → FAIL；Qwen3 项为 M1 后新增，当前标 optional
ANCHORS = [
    ("宪法层", "doc/plan/plan_v2.md", "doc/plan/plan_v2.constitution.sha256", True),
    ("修正案001", "doc/plan/amendment_001.md", "doc/plan/amendment_001.sha256", True),
    ("修正案002", "doc/plan/amendment_002.md", "doc/plan/amendment_002.sha256", True),
    ("见证者立法003", "doc/plan/amendment_003_witness_reaction.md", "doc/plan/amendment_003.sha256", True),
    ("修正案004", "doc/plan/amendment_004.md", "doc/plan/amendment_004.sha256", True),
    ("修正案005", "doc/plan/amendment_005.md", "doc/plan/amendment_005.sha256", True),
    # M2 规格独立锚定：与修正案005 并列，不追加条款；冻结后为 M2 唯一合法训练依据
    ("M2训练设计预注册", "doc/plan/m2_training_spec.md", "doc/plan/m2_training_spec.sha256", True),
    # 显存新门裁决（2026-12-01）：附录A换门 + 新门预注册，独立锚定
    ("附录A修订登记", "doc/plan/appendix_a.md", "doc/plan/appendix_a.sha256", True),
    ("M2显存新门预注册", "doc/plan/m2_vram_gate_preregistration.md", "doc/plan/m2_vram_gate_preregistration.sha256", True),
    # M2 证据段六超参（2026-12-01）：独立预注册包，超参唯一来源
    ("M2证据段超参预注册", "doc/plan/m2_evidence_train_preregistration.json", "doc/plan/m2_evidence_train_preregistration.sha256", True),
    ("底座决策备忘", "doc/plan/base_decision_memo.md", "doc/plan/base_decision_memo.sha256", True),
    ("表达层规格", "doc/plan/expression_spec.md", "doc/plan/expression_spec.sha256", True),
    ("修正后计划v2", "doc/plan/roadmap_v2.md", "doc/plan/roadmap_v2.sha256", True),
    ("视角字段模板", "v2/journal_template.json", "v2/journal_template.sha256", True),
    # M1 后新增（1.5 档案连续性核验）——已随修正案005落盘转强制
    ("Qwen3机制层复验", "doc/plan/qwen3_mechanism_recheck.json", "doc/plan/qwen3_mechanism_recheck.sha256", True),
    ("Qwen3哨兵表v2", "v2/sentinel_labels_qwen3.json", "v2/sentinel_labels_qwen3.sha256", True),
    # 修正案007（2026-12-03 建造者签字后由执行者登记，裁定 D3/D8-1）
    ("修正案007操作者侧纪律", "doc/阶段三_1202立法线/amendment_007_operator_discipline.DRAFT.md",
     "doc/阶段三_1202立法线/amendment_007_operator_discipline.DRAFT.md.sha256", True),
    # S2-4 走①区分实验（2026-12-03 建造者裁决'先走①'后由执行者登记）：v17 数据与验收
    ("S2-4区分实验场景库", "v2/scenarios_v2.json", "v2/scenarios_v2.json.sha256", True),
    ("S2-4区分实验验收预注册", "m2/accept_v17_preregistration.json", "m2/accept_v17_preregistration.sha256", True),
    # S2-5 走②底座升级（2026-12-04 建造者裁决'走②批准启动，Qwen3-14B 起点放行'后由执行者登记）
    ("S2-5走②验收预注册", "m2/accept_v18_preregistration.json", "m2/accept_v18_preregistration.sha256", True),
]

JOURNALS = [
    "v2/phase_a_journal.jsonl", "v2/phase_b_journal.jsonl",
    "v2/phase_c_journal_v2.jsonl", "v2/annulments.jsonl",
]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify() -> dict:
    results = []
    for label, src, anchor_path, required in ANCHORS:
        s, a = resolve(src), resolve(anchor_path)
        rec = {"label": label, "source": src, "required": required,
               "resolved_source": str(s.relative_to(ROOT)).replace("\\", "/")}
        if not s.exists():
            rec.update(status="MISSING_SRC", ok=not required)
        elif not a.exists():
            rec.update(status="MISSING_ANCHOR", ok=not required)
        elif label == "宪法层":
            # 宪法锚点是"六卷正文切片"哈希（dd05d187…），不是全文哈希（ff435928…）。
            # 派生链：verify_constitution.py::split_layers() → SHA256(constitution)。
            from v2.verify_constitution import verify as cv
            h = cv()["constitution_sha256"]
            rec.update(sha=h[:16], ok=h in a.read_text(encoding="utf-8"),
                       derivation="constitution-layer-slice via verify_constitution.py",
                       status="OK" if h in a.read_text(encoding="utf-8") else "HASH_MISMATCH")
        else:
            h = _sha(s)
            rec.update(sha=h[:16], ok=h in a.read_text(encoding="utf-8"),
                       status="OK" if h in a.read_text(encoding="utf-8") else "HASH_MISMATCH")
        results.append(rec)

    jr = []
    for src in JOURNALS:
        p = ROOT / src
        if not p.exists():
            jr.append({"source": src, "ok": False, "status": "MISSING"})
            continue
        from v2.journal import Journal
        ok, bad = Journal(p).verify()
        jr.append({"source": src, "lines": len(Journal(p).entries),
                   "ok": ok, "status": "OK" if ok else f"BROKEN@{bad[:3]}"})

    ok = all(r["ok"] for r in results) and all(r["ok"] for r in jr)
    return {"anchors": results, "journals": jr, "verdict": "PASS" if ok else "FAIL"}


if __name__ == "__main__":
    import json
    out = verify()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    sys.exit(0 if out["verdict"] == "PASS" else 1)
