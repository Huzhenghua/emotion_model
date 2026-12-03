# -*- coding: utf-8 -*-
"""S2-4 v17 产物核对：版本v17 训练报告自洽性逐项对账，任一项对不上即停。

用法：python -u m2/check_v17_product.py
产出：m2/v17_product_check.json

与 check_v16_product 的差别：v17 权重哈希在训练完成前不可预知，因此期望值不写死
权重量，改为**报告自述哈希 vs 本地按同一方法重算**的强对账（这正是收据义务的本义）；
其余期望值仍是既有记录/锚点的字面值：
  1. 训练报告.json verdict == RUN_COMPLETED，steps 2000/2000
  2. 最终权重哈希：报告自述值 == 本地对 checkpoints/step_2000 目录重算值
  3. base 哈希前后均 == 895b80d9…（与 v16 同一底座，base 权重不在本地，不重算）
  4. 版本清单.json / 训练报告 prereg 哈希 == m2_evidence 预注册文件实算且在锚点内
  5. spec 文件实算 == 锚定哈希 ba9d95f1…
  6. scenario_library == v2/scenarios_v2.json；registry 四组规模 == 24/16/24/8（从冻结库独立重算）
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v2.doc_paths import ROOT, resolve  # noqa: E402
from m2.data import build_pairs  # noqa: E402

VERSION_DIR = ROOT / "output/训练结果/版本v17"
SPEC = resolve("doc/plan/m2_training_spec.md")
PREREG = resolve("doc/plan/m2_evidence_train_preregistration.json")
PREREG_ANCHOR = ROOT / "doc/plan/m2_evidence_train_preregistration.sha256"

# 期望值：既有锚点/记录的字面值 + S2-4 区分实验注册规模（scenarios_v2.json 冻结值）
EXPECTED = {
    "verdict": "RUN_COMPLETED",
    "steps": 2000,
    "base_sha256": "895b80d9696c2319350406fb3d3ef3bf3544aa4f92f3bf0756a484222b827a70",
    "spec_sha256": "ba9d95f1f1ecf02c20b2040d8c1c8bb06ed92f6c3dfcd053b084e95a7639f765",
    "scenario_library": "v2/scenarios_v2.json",
    "counts": {"train": 24, "held_out": 16, "rewrite": 24, "control": 8},
}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
    prereg_file_hash = _sha(PREREG)
    registry_counts = build_pairs("v2")[1]["counts"]
    rows = {
        "terminal_verdict": (rep["verdict"] == EXPECTED["verdict"], rep["verdict"]),
        "steps_planned": (rep["steps_planned"] == EXPECTED["steps"], rep["steps_planned"]),
        "steps_completed": (rep["steps_completed"] == EXPECTED["steps"], rep["steps_completed"]),
        "recomputed_weight_hash": (recomputed is not None and
                                   rep["final_weights"]["weight_hash_sha256"] == recomputed,
                                   (recomputed or "checkpoint 缺失")[:16] + "…"),
        "base_hash_start": (rep["base_hash_start"] == EXPECTED["base_sha256"],
                            rep["base_hash_start"][:16] + "…"),
        "base_hash_end": (rep["base_hash_end"] == EXPECTED["base_sha256"],
                          rep["base_hash_end"][:16] + "…"),
        "base_frozen_flag": (rep["base_frozen"] is True, rep["base_frozen"]),
        "manifest_base_hash": (man["base_sha256"] == EXPECTED["base_sha256"],
                               man["base_sha256"][:16] + "…"),
        "manifest_prereg_hash_is_file": (man["prereg_sha256"] == prereg_file_hash,
                                         man["prereg_sha256"][:16] + "…"),
        "report_prereg_hash_is_file": (rep["prereg_sha256"] == prereg_file_hash,
                                       rep["prereg_sha256"][:16] + "…"),
        "prereg_file_in_anchor": (prereg_file_hash in PREREG_ANCHOR.read_text(encoding="utf-8"),
                                  "m2_evidence 预注册锚点"),
        "spec_file_hash_matches_anchor": (_sha(SPEC) == EXPECTED["spec_sha256"], "spec 文件实算"),
        "scenario_library": (rep.get("scenario_library") == EXPECTED["scenario_library"],
                             rep.get("scenario_library")),
        "registry_counts": (registry_counts == EXPECTED["counts"], registry_counts),
    }
    ok = all(v[0] for v in rows.values())
    return {
        "verdict": "PASS" if ok else "FAIL",
        "checks": {k: {"ok": v[0], "seen": v[1]} for k, v in rows.items()},
        "note": ("v17 权重哈希训练前不可预知，期望值不写死：报告自述哈希 vs 本地同方法重算"
                 "强对账；其余期望值全部是既有锚点与 scenarios_v2 冻结规模的字面值。"),
        "verdict_enum": ["PASS", "PASS_NOT_STARTED", "FAIL", "ERROR"],
    }


if __name__ == "__main__":
    out = check()
    out_path = Path(__file__).resolve().parent / "v17_product_check.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out["checks"].items():
        print(f"  {'PASS' if v['ok'] else 'FAIL'}  {k}: {v['seen']}")
    print(f"[S2-4] v17 产物核对 verdict={out['verdict']} -> {out_path.name}")
    sys.exit(0 if out["verdict"] == "PASS" else 1)
