# -*- coding: utf-8 -*-
"""文档路径解析层（2026-12-03 doc 目录三阶段整合的配套，零语义变更）。

doc/ 重组后旧路径 ``doc/plan/<f>``、``doc/plan-1202/<f>``、``doc/report/<f>`` 不再存在。
本模块把旧路径解析到现行位置；旧路径仍然存在时（例如云端尚未同步新目录）原样返回，
因此同一份代码在新旧两种目录布局下行为一致。被锚定文件内容未变，哈希不变。

本模块不做任何立法或路径偏好：只回答"这个文件现在在哪"。
"""
from __future__ import annotations

from pathlib import Path

# 仓库根：云端即 /workspace；本地为仓库所在目录
ROOT = Path(__file__).resolve().parent.parent

# 旧目录前缀 → 现行候选目录（按优先级；首个"存在"者胜）
LEGACY_MAP = {
    "doc/plan": (
        "doc/阶段二_v2工程/原始文档",   # 宪法、修正案、M2 规格与预注册等 15 个锚点所在
        "doc/阶段一_7B线封账/原始文档",
        "doc/阶段三_1202立法线/原始文档",
    ),
    "doc/plan-1202": (
        "doc/阶段三_1202立法线",
        "doc/阶段三_1202立法线/原始文档",
    ),
    "doc/report": (
        "doc/阶段三_1202立法线/原始文档",
    ),
}


def resolve(rel: str | Path) -> Path:
    """把相对仓库根的路径解析到现行位置。解析不到时返回原路径（保持 MISSING 语义）。"""
    p = ROOT / rel
    if p.exists():
        return p
    name = Path(rel).as_posix()
    for legacy, candidates in LEGACY_MAP.items():
        if name == legacy or name.startswith(legacy + "/"):
            rest = name[len(legacy):].lstrip("/")
            for cand in candidates:
                q = (ROOT / cand / rest) if rest else (ROOT / cand)
                if q.exists():
                    return q
            break
    return p
