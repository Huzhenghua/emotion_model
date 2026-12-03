# -*- coding: utf-8 -*-
"""案卷：操作者侧 append-only 哈希链记录。

- 不 import v2/，不共享其代码路径。
- 条目字段：seq / ts / kind / body / prev_hash / hash；
  hash = sha256(规范 JSON(条目去掉 hash))，prev_hash 为上一条的 hash，首条为 64 个 "0"。
- 只追加；崩溃留下的半行（未提交）在下次 append 前先原样保全到 <案卷名>.partial.log，再截去；已提交条目不动。
- 红线：不存她的内部读数；本模块不得进入她的上下文或任何评估脚本的输入。
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "schema.json"
GENESIS_PREV = "0" * 64


class DocketError(Exception):
    """案卷通用错误。"""


class SchemaViolation(DocketError):
    """kind 不在 schema、缺必填字段、缺 evidence 或触碰红线。"""


class ChainError(DocketError):
    """哈希链断裂。"""


def _canonical(obj) -> str:
    """规范 JSON：键排序、紧凑分隔、保留非 ASCII。"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def entry_hash(entry_without_hash: dict) -> str:
    """条目哈希：对去掉 hash 的整个条目（含 prev_hash）做规范 JSON 后 sha256。"""
    return hashlib.sha256(_canonical(entry_without_hash).encode("utf-8")).hexdigest()


def load_schema(schema_path=None) -> dict:
    with open(schema_path or SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


def _check_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def check_body(kind: str, body, schema: dict) -> None:
    """按 schema 校验 body；不合规抛 SchemaViolation。"""
    if kind not in schema["kinds"]:
        raise SchemaViolation(f"kind 不在 schema: {kind!r}")
    if not isinstance(body, dict):
        raise SchemaViolation("body 必须是对象")
    for key, spec in schema["common_required"].items():
        if key not in body:
            raise SchemaViolation(f"body 缺必填字段: {key}")
        if spec.get("type") == "str" and not _check_str(body[key]):
            raise SchemaViolation(f"字段 {key} 必须是非空字符串")
    for key, spec in schema["kinds"][kind]["required"].items():
        if spec.get("optional"):
            continue
        if key not in body:
            raise SchemaViolation(f"kind={kind} 缺必填字段: {key}")
        typ = spec.get("type")
        val = body[key]
        if typ == "str" and not _check_str(val):
            raise SchemaViolation(f"字段 {key} 必须是非空字符串")
        if "enum" in spec and val not in spec["enum"]:
            raise SchemaViolation(f"字段 {key} 必须是 {spec['enum']} 之一，得到 {val!r}")
    for bad in schema.get("forbidden_body_keys", []):
        if bad in body:
            raise SchemaViolation(f"红线：案卷不得存她的内部读数（字段 {bad}）")


class Docket:
    """单文件案卷（JSONL，每行一条）。首次 append 时才创建文件。"""

    def __init__(self, path, schema_path=None):
        self.path = Path(path)
        self.schema = load_schema(schema_path)

    # ---- 读 ----
    def _read_bytes(self) -> bytes:
        if not self.path.exists():
            return b""
        return self.path.read_bytes()

    @staticmethod
    def _split_committed(raw: bytes):
        """按换行切分；末尾无换行的半行视为未提交（torn）。"""
        if not raw:
            return [], b""
        if raw.endswith(b"\n"):
            return raw[:-1].split(b"\n"), b""
        head, _, tail = raw.rpartition(b"\n")
        return (head.split(b"\n") if head else []), tail

    def read_all(self) -> list[dict]:
        """返回文件中所有完整行解析出的条目（不校验链）；半行不计入。"""
        lines, _ = self._split_committed(self._read_bytes())
        return [json.loads(l.decode("utf-8")) for l in lines if l.strip()]

    def replay(self) -> list[dict]:
        """从头重放：逐条重算哈希；链断或文件不完整抛 ChainError。"""
        if self._split_committed(self._read_bytes())[1]:
            raise ChainError("文件末尾有未提交的半行")
        entries = self.read_all()
        prev = GENESIS_PREV
        for i, e in enumerate(entries, start=1):
            if e.get("seq") != i or e.get("prev_hash") != prev:
                raise ChainError(f"第 {i} 条 seq/prev_hash 不连续")
            if e.get("hash") != entry_hash({k: v for k, v in e.items() if k != "hash"}):
                raise ChainError(f"第 {i} 条 hash 不符")
            prev = e["hash"]
        return entries

    def verify_chain(self) -> tuple[bool, list[int]]:
        """整链校验；返回 (是否完好, 坏条目的 seq 列表，1 起)。半行记为 len+1。"""
        raw = self._read_bytes()
        lines, torn = self._split_committed(raw)
        bad = []
        prev = GENESIS_PREV
        for i, line in enumerate(lines, start=1):
            try:
                e = json.loads(line.decode("utf-8")) if line.strip() else None
                ok = (isinstance(e, dict) and e.get("seq") == i and e.get("prev_hash") == prev
                      and e.get("hash") == entry_hash({k: v for k, v in e.items() if k != "hash"}))
            except (ValueError, UnicodeDecodeError):
                ok = False
            if not ok:
                bad.append(i)
            if isinstance(e, dict) and isinstance(e.get("hash"), str):
                prev = e["hash"]
        if torn:
            bad.append(len(lines) + 1)
        return (not bad), bad

    # ---- 写 ----
    @property
    def partial_path(self) -> Path:
        """半行留痕文件：<案卷文件名>.partial.log，与案卷同目录，只追加。"""
        return self.path.with_name(self.path.name + ".partial.log")

    def _preserve_partial(self, torn: bytes) -> Path:
        """截断前把未提交半行原样保全到 .partial.log（真实 UTC 时间 + 十六进制字节 + 文件名）。"""
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "file": self.path.name,
            "bytes_hex": torn.hex(),
            "text": torn.decode("utf-8", errors="backslashreplace"),
        }
        with open(self.partial_path, "ab") as f:
            f.write((_canonical(record) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        return self.partial_path
    def append(self, kind: str, body: dict) -> dict:
        """追加一条；校验失败抛 SchemaViolation，链已断抛 ChainError。返回写入的条目。"""
        check_body(kind, body, self.schema)
        raw = self._read_bytes()
        lines, torn = self._split_committed(raw)
        if torn:
            # 半行是崩溃遗留的未提交写入：先留痕保全到 .partial.log，再截去续写；已提交条目不动
            self._preserve_partial(torn)
            committed_len = len(raw) - len(torn)
            with open(self.path, "r+b") as f:
                f.truncate(committed_len)
                f.flush()
                os.fsync(f.fileno())
            raw = raw[:committed_len]
        entries = [json.loads(l.decode("utf-8")) for l in lines if l.strip()]
        ok, bad = self.verify_chain()
        if not ok:
            raise ChainError(f"案卷链已断，拒绝追加；坏条目 seq={bad}")
        prev = entries[-1]["hash"] if entries else GENESIS_PREV
        seq = len(entries) + 1
        entry = {
            "seq": seq,
            "ts": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "kind": kind,
            "body": body,
            "prev_hash": prev,
        }
        entry["hash"] = entry_hash(entry)
        line = _canonical(entry) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "ab") as f:
            f.write(line.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        return entry
