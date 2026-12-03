# -*- coding: utf-8 -*-
"""生成云端增量上传包（只含代码与文档，不含任何权重、缓存或备份目录）。

用法：python -X utf8 make_cloud_package.py
产物：upload/<日期>/emotion_model_delta_<日期>.tar.gz、SHA256SUMS、说明.md

设计：在云端 /workspace 解包后是**覆盖式叠加**——只替换下列清单里的文件，不删除云端已有的
任何文件（旧 doc/plan/ 等保留；v2/doc_paths.py 让新旧两种目录布局都能工作）。
"""
from __future__ import annotations

import hashlib
import tarfile
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAMP = date.today().isoformat()
OUT_DIR = ROOT / "upload" / STAMP
OUT_TAR = OUT_DIR / f"emotion_model_delta_{STAMP.replace('-', '')}.tar.gz"

# 纳入清单：(路径，是否递归目录)。全部相对仓库根。
INCLUDE = [
    ("v2/doc_paths.py", False),
    ("v2/anchor_manifest.py", False),
    ("v2/verify_constitution.py", False),
    ("v2/witness.py", False),
    ("v2/annulment.py", False),
    ("v2/smoke_runtime_interface.py", False),
    ("v2/scenarios_v2.json", False),
    ("v2/scenarios_v2.json.sha256", False),
    ("m2", True),
    ("docket", True),
    ("window", True),
    ("doc/阶段三_1202立法线", True),
    ("doc/eval_protocol_v2.md", False),
    ("doc/eval_protocol_v2.md.sha256", False),
    ("doc/阶段二_v2工程/计划摘要.md", False),
    ("doc/阶段一_7B线封账/计划摘要.md", False),
    ("doc/version.md", False),
    ("doc/mistake.md", False),
]
EXCLUDE_SUFFIX = (".pyc", ".pyo", ".pid", ".log")
EXCLUDE_NAMES = {"__pycache__", "doc_backup", ".unpack_tmp"}


def collect() -> list[Path]:
    files: list[Path] = []
    for rel, recursive in INCLUDE:
        p = ROOT / rel
        if not p.exists():
            continue
        if p.is_file():
            files.append(p)
        elif recursive:
            for f in sorted(p.rglob("*")):
                if f.is_file() and not f.name.endswith(EXCLUDE_SUFFIX) \
                        and not (set(f.parts) & EXCLUDE_NAMES):
                    files.append(f)
    return files


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    files = collect()
    weights = [f for f in files if f.name.endswith((".safetensors", ".pt", ".bin"))]
    assert not weights, f"上传包不得含权重：{weights}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT_TAR, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        for f in files:
            tf.add(f, arcname="./" + f.relative_to(ROOT).as_posix())
    lines = [f"{sha(f)}  {f.relative_to(ROOT).as_posix()}" for f in files]
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    size = OUT_TAR.stat().st_size
    tar_sha = sha(OUT_TAR)
    readme = (
        f"# {STAMP}：plan-1202 增量上传包\n\n"
        f"- `emotion_model_delta_{STAMP.replace('-', '')}.tar.gz`：{len(files)} 个文件、{size / 1024:.0f} KB；"
        f"包 SHA-256 `{tar_sha}`。\n"
        f"- `SHA256SUMS`：全部成员文件哈希；上云后可 `sha256sum -c SHA256SUMS --quiet` 校验。\n"
        f"- 不含任何权重、缓存或备份目录；解包为覆盖式叠加，不删除云端已有文件。\n"
        f"- 工序、签字点与停喊点一律以包内 `doc/阶段三_1202立法线/云端运行手册.md` 为准。\n"
    )
    (OUT_DIR / "说明.md").write_text(readme, encoding="utf-8")
    print(f"文件 {len(files)} 个，包 {size / 1024:.0f} KB -> {OUT_TAR}")
    print(f"包 SHA-256 {tar_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
