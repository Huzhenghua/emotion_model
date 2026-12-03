# -*- coding: utf-8 -*-
"""盲读批处理（W1-1）：生成记录与条件标签物理分离。

流程：build() 生成 `gen_<run>.jsonl`（只含 unit_id 与文本）→ 评分进程在看不到条件密钥的
情况下打分 → 评分文件哈希落盘 → unblind() 才允许合并密钥出分析表。

红线：评分进程一旦触碰条件密钥文件即抛 PermissionError 并记拒绝事件（照 v2/witness.py
里 ObservationGuard 的禁读硬拒绝形态）；揭盲后评分文件字节必须不变。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

KEY_PREFIX = "key_"
UNIT_ID_LEN = 16


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit_id(run_salt: str, seq: int) -> str:
    """只由 run_salt 与 seq 派生；不含任何条件信息。"""
    return hashlib.sha256(f"{run_salt}|{seq}".encode("utf-8")).hexdigest()[:UNIT_ID_LEN]


class ObservationGuard:
    """禁读硬拒绝：凡路径名以 key_ 开头，抛 PermissionError 并把拒绝事件追加到 denials.log。"""

    def __init__(self, watch_dir: str | Path):
        self.watch_dir = Path(watch_dir)

    def check(self, path: str | Path) -> Path:
        p = Path(path)
        if p.name.startswith(KEY_PREFIX):
            with (self.watch_dir / "denials.log").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "denied", "path": p.name}, ensure_ascii=False) + "\n")
            raise PermissionError(f"评分进程不得读取条件密钥：{p.name}")
        return p


def build(gen_rows: list[dict], run_salt: str, key_dir: str | Path,
          out_dir: str | Path, run: str) -> dict:
    """gen_rows：每条 {condition, text}。产出文件与密钥文件分目录存放。"""
    key_dir, out_dir = Path(key_dir), Path(out_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_path, key_path = out_dir / f"gen_{run}.jsonl", key_dir / f"{KEY_PREFIX}{run}.json"
    key: dict[str, str] = {}
    with gen_path.open("w", encoding="utf-8") as f:
        for seq, row in enumerate(gen_rows):
            uid = unit_id(run_salt, seq)
            f.write(json.dumps({"unit_id": uid, "text": row["text"]}, ensure_ascii=False) + "\n")
            key[uid] = row["condition"]
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"gen": str(gen_path), "key": str(key_path), "n": len(gen_rows)}


class Scorer:
    """评分进程：只认 gen 文件与自己的评分结果；对条件密钥硬拒绝。"""

    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.guard = ObservationGuard(self.out_dir)

    def read(self, path: str | Path) -> str:
        return self.guard.check(path).read_text(encoding="utf-8")

    def score(self, run: str, score_fn) -> dict:
        """score_fn(unit: dict) -> dict；评分员只见 unit_id 与文本。"""
        rows = [json.loads(l) for l in self.read(self.out_dir / f"gen_{run}.jsonl").splitlines() if l.strip()]
        scores = {u["unit_id"]: score_fn(u) for u in rows}
        out = self.out_dir / f"scores_{run}.json"
        out.write_text(json.dumps(scores, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        (self.out_dir / f"scores_{run}.json.sha256").write_text(f"{sha256_of(out)}  {out.name}\n", encoding="utf-8")
        return {"scores": str(out), "n": len(scores)}

    def load_key(self, run: str, key_dir: str | Path) -> dict:
        """供揭盲后的复算进程使用；评分进程若调用，会被 ObservationGuard 硬拒绝。"""
        return json.loads(self.read(Path(key_dir) / f"{KEY_PREFIX}{run}.json"))


def unblind(run: str, key_dir: str | Path, out_dir: str | Path) -> dict:
    """揭盲：评分文件已落盘且哈希已记录才允许；揭盲后评分文件字节必须不变。"""
    key_dir, out_dir = Path(key_dir), Path(out_dir)
    scores = out_dir / f"scores_{run}.json"
    anchor = out_dir / f"scores_{run}.json.sha256"
    if not scores.exists() or not anchor.exists():
        raise PermissionError("揭盲前评分文件与其 SHA-256 必须已落盘")
    before = sha256_of(scores)
    if before not in anchor.read_text(encoding="utf-8"):
        raise PermissionError("评分文件与已记录的哈希不符，拒绝揭盲")
    key = json.loads((key_dir / f"{KEY_PREFIX}{run}.json").read_text(encoding="utf-8"))
    got = json.loads(scores.read_text(encoding="utf-8"))
    analysis = [{"unit_id": uid, "condition": key[uid], "score": got[uid]} for uid in sorted(got)]
    (out_dir / f"analysis_{run}.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"analysis": str(out_dir / f"analysis_{run}.json"), "n": len(analysis),
            "scores_bytes_unchanged": sha256_of(scores) == before}
