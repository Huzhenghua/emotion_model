# -*- coding: utf-8 -*-
"""试探前置检查器：试探启动前三条齐备才放行，任一不满足抛 PermissionError。

① 案卷里有该 probe_id 的 probe_intent；
② 该 probe_intent 带 prereg_hash；
③ 预注册包文件 status == FROZEN，且文件 sha256 在其同名 .sha256 侧车文件里。
全部路径由调用方传入，不写死绝对路径。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .docket import ChainError, Docket, DocketError

FROZEN = "FROZEN"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidecar_hashes(path: Path) -> set[str]:
    """解析侧车文件里的所有 64 位十六进制串（兼容 "<hash>  <file>" 形式）。"""
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r"\b[0-9a-fA-F]{64}\b", text))


def require(probe_id: str, docket_path, prereg_path, schema_path=None) -> dict:
    """三条齐备返回说明 dict；任一不满足抛 PermissionError。"""
    # ① 案卷里必须有该 probe_id 的 probe_intent（链断同样拒绝）
    try:
        entries = Docket(docket_path, schema_path=schema_path).replay()
    except (DocketError, ValueError, OSError) as exc:
        raise PermissionError(f"案卷不可重放，拒绝: {exc}") from exc
    intents = [e for e in entries if e.get("kind") == "probe_intent"
               and e.get("body", {}).get("probe_id") == probe_id]
    if not intents:
        raise PermissionError(f"案卷里没有 probe_id={probe_id!r} 的 probe_intent，拒绝")

    # ② probe_intent 必须带 prereg_hash
    prereg_hash = intents[-1]["body"].get("prereg_hash")
    if not isinstance(prereg_hash, str) or not _HEX64.match(prereg_hash):
        raise PermissionError(f"probe_id={probe_id!r} 的 probe_intent 缺少有效 prereg_hash，拒绝")

    # ③ 预注册包 FROZEN 且哈希在侧车里
    prereg = Path(prereg_path)
    sidecar = prereg.with_name(prereg.name + ".sha256")
    if not prereg.is_file():
        raise PermissionError(f"预注册包不存在: {prereg}")
    if not sidecar.is_file():
        raise PermissionError(f"预注册包缺少 .sha256 侧车文件: {sidecar}")
    try:
        package = json.loads(prereg.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise PermissionError(f"预注册包不是合法 JSON: {exc}") from exc
    if package.get("status") != FROZEN:
        raise PermissionError(f"预注册包 status={package.get('status')!r}，不是 {FROZEN}，拒绝")
    file_hash = _sha256_file(prereg)
    if file_hash not in _sidecar_hashes(sidecar):
        raise PermissionError("预注册包 sha256 与侧车文件不符，拒绝")

    return {
        "probe_id": probe_id,
        "intent_seq": intents[-1]["seq"],
        "prereg_hash": prereg_hash,
        "prereg_path": str(prereg),
        "prereg_file_sha256": file_hash,
        "status": FROZEN,
    }
