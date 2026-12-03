# -*- coding: utf-8 -*-
"""S2-1 v16 产物核对：v16 产物与 doc/version.md 末条记录逐项对上，任一项对不上即停。

用法：python -u m2/check_v16_product.py
产出：m2/v16_product_check.json

对账项（期望值逐字取自 doc/version.md「M2 证据段 ⑧ 终态（2026-12-01）」与
「M2 证据段授权激活」两节，以及已哈希锚定的预注册包）：
  1. 训练报告.json 终态 verdict == RUN_COMPLETED
  2. 最终权重哈希 == 901fd7f365b0dd27…（按训练报告自述的 hash_method 本地重算）
  3. base 哈希前后均 == 895b80d9…（训练报告两字段相等；base 权重不在本地，不重算）
  4. 版本清单.json 三哈希：超参 5168f54e… / base 895b80d9… / spec ba9d95f1…
  5. recovery 字段如实：resume_from=1500, mode=soft, trajectory_continuous=false
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v2.doc_paths import ROOT, resolve  # noqa: E402

VERSION_DIR = ROOT / "output/训练结果/版本v16"
SPEC = resolve("doc/plan/m2_training_spec.md")
PREREG = resolve("doc/plan/m2_evidence_train_preregistration.json")

# 期望值：全部是既有记录/锚点的字面值，本脚本不定义任何新数值
EXPECTED = {
    "verdict": "RUN_COMPLETED",
    "steps_planned": 2000,            # 预注册包 hyperparameters.steps
    "steps_completed": 2000,
    "weight_hash_sha256": "901fd7f365b0dd27ea21ce9c6561d7c79185dac52bcb03864a987927e0770812",
    "base_sha256": "895b80d9696c2319350406fb3d3ef3bf3544aa4f92f3bf0756a484222b827a70",
    "prereg_sha256": "5168f54e00a33178be2e6d291d1b82f37e6acc286b01d9f0902a854282a12134",
    "spec_sha256": "ba9d95f1f1ecf02c20b2040d8c1c8bb06ed92f6c3dfcd053b084e95a7639f765",
    "recovery": {"resume_from": 1500, "mode": "soft", "trajectory_continuous": False},
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dir_hash(ckpt: Path) -> str:
    """与 m2/train.py::train() 收据义务逐字同一的目录哈希方法。"""
    wh = hashlib.sha256()
    for f in sorted(ckpt.rglob("*"), key=lambda p: str(p.relative_to(ckpt))):
        if f.is_file():
            wh.update(str(f.relative_to(ckpt)).encode("utf-8"))
            wh.update(f.read_bytes())
    return wh.hexdigest()


def check() -> dict:
    rep = json.loads((VERSION_DIR / "训练报告.json").read_text(encoding="utf-8"))
    man = json.loads((VERSION_DIR / "版本清单.json").read_text(encoding="utf-8"))
    ckpt = VERSION_DIR / "checkpoints/step_2000"
    recomputed = dir_hash(ckpt) if ckpt.exists() else None
    rows = {
        "terminal_verdict": (rep["verdict"] == EXPECTED["verdict"], rep["verdict"]),
        "steps_planned": (rep["steps_planned"] == EXPECTED["steps_planned"], rep["steps_planned"]),
        "steps_completed": (rep["steps_completed"] == EXPECTED["steps_completed"], rep["steps_completed"]),
        "recorded_weight_hash": (rep["final_weights"]["weight_hash_sha256"] == EXPECTED["weight_hash_sha256"],
                                 rep["final_weights"]["weight_hash_sha256"][:16] + "…"),
        "recomputed_weight_hash": (recomputed == EXPECTED["weight_hash_sha256"],
                                   (recomputed or "checkpoint 缺失")[:16] + "…"),
        "base_hash_start": (rep["base_hash_start"] == EXPECTED["base_sha256"], rep["base_hash_start"][:16] + "…"),
        "base_hash_end": (rep["base_hash_end"] == EXPECTED["base_sha256"], rep["base_hash_end"][:16] + "…"),
        "base_frozen_flag": (rep["base_frozen"] is True, rep["base_frozen"]),
        "manifest_prereg_hash": (man["prereg_sha256"] == EXPECTED["prereg_sha256"], man["prereg_sha256"][:16] + "…"),
        "manifest_base_hash": (man["base_sha256"] == EXPECTED["base_sha256"], man["base_sha256"][:16] + "…"),
        "manifest_spec_hash": (man["spec_sha256"] == EXPECTED["spec_sha256"], man["spec_sha256"][:16] + "…"),
        "report_prereg_hash": (rep["prereg_sha256"] == EXPECTED["prereg_sha256"], rep["prereg_sha256"][:16] + "…"),
        "recovery_fields": (rep["recovery"]["resume_from"] == 1500 and rep["recovery"]["mode"] == "soft"
                            and rep["recovery"]["trajectory_continuous"] is False,
                            {k: rep["recovery"][k] for k in ("resume_from", "mode", "trajectory_continuous")}),
        "spec_file_hash_matches_anchor": (_sha(SPEC) == EXPECTED["spec_sha256"], "spec 文件实算"),
        "prereg_file_hash_matches_anchor": (_sha(PREREG) == EXPECTED["prereg_sha256"], "预注册包文件实算"),
    }
    ok = all(v[0] for v in rows.values())
    return {
        "verdict": "PASS" if ok else "FAIL",
        "checks": {k: {"ok": v[0], "seen": v[1]} for k, v in rows.items()},
        "note": ("base 权重不在本地：base 哈希只做文档对账，不重算；"
                 "最终权重哈希按训练报告自述方法对 checkpoints/step_2000 目录本地重算。"
                 "期望值全部是既有记录与锚点的字面值。"),
        "verdict_enum": ["PASS", "PASS_NOT_STARTED", "FAIL", "ERROR"],
    }


if __name__ == "__main__":
    out = check()
    out_path = Path(__file__).resolve().parent / "v16_product_check.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out["checks"].items():
        print(f"  {'PASS' if v['ok'] else 'FAIL'}  {k}: {v['seen']}")
    print(f"[S2-1] v16 产物核对 verdict={out['verdict']} -> {out_path.name}")
    sys.exit(0 if out["verdict"] == "PASS" else 1)
