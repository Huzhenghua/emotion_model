# -*- coding: utf-8 -*-
"""修正案002：证物更正纪律 —— 永不删除，只追加 annulment 事件入链。

宪法依据：附4（append-only 权威于 checkpoint）+ #14 教训。
"自动封存、哈希绑定"的全部分量来自不可撤销；若误报即删除，"证物不可删"
就开了第一个口子。撤销形态：追加 annulment 事件，指向原证物哈希、
写明理由，原记录保留为"已撤销"状态。

同时提供里程碑自动封存的前置类型合法性检查（结构性替换值守者注意力）：
哨兵标签（none / fallback / sentinel）不得作为里程碑证物的类型字段。
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 2026-12-03：v2/ 数据文件按本文件位置定位（云端即 /workspace/v2/…，同一路径）
_V2_DIR = Path(__file__).resolve().parent
CHAIN_PATH = _V2_DIR / "annulments.jsonl"
SENTINEL_PATH = _V2_DIR / "sentinel_labels.json"
GENESIS = "0" * 64


def _digest(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _load() -> list[dict]:
    if not CHAIN_PATH.exists():
        return []
    return [json.loads(l) for l in CHAIN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def sentinel_labels() -> dict:
    return json.loads(SENTINEL_PATH.read_text(encoding="utf-8"))


def is_valid_milestone_type(label: str | None) -> bool:
    """里程碑盖章前的类型合法性检查：必须在授权类型表内且不在哨兵表内。"""
    if not label or not isinstance(label, str):
        return False
    cfg = sentinel_labels()
    if label in cfg["sentinel_labels"]:
        return False
    return label in cfg["authorized_milestone_types"]


def append_annulment(target_evidence: str | Path, original_hash: str,
                     reason: str, note: str = "") -> dict:
    """追加撤销事件；不改写、不删除原证物。"""
    entries = _load()
    prev = entries[-1]["hash"] if entries else GENESIS
    event = {
        "seq": len(entries) + 1,
        "event": "annulment",
        "target_evidence": str(Path(target_evidence).name),
        "target_hash": original_hash,
        "reason": reason,
        "note": note,
        "status_effect": "原证物保留，状态置为'已撤销'",
        "prev_hash": prev,
        "wall_clock": __import__("datetime").datetime.now().isoformat(),
    }
    event["hash"] = _digest(event)
    with CHAIN_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
    return event


def verify_chain() -> tuple[bool, list[int]]:
    entries = _load()
    prev, bad = GENESIS, []
    for i, e in enumerate(entries):
        body = {k: v for k, v in e.items() if k != "hash"}
        if body.get("prev_hash") != prev or _digest(body) != e.get("hash"):
            bad.append(i)
        prev = e.get("hash", GENESIS)
    return not bad, bad


if __name__ == "__main__":
    print(json.dumps({"chain_ok": verify_chain()[0],
                      "annulments": len(_load()),
                      "sentinel_check_none": is_valid_milestone_type("none"),
                      "sentinel_check_request": is_valid_milestone_type("request")},
                     ensure_ascii=False, indent=2))
