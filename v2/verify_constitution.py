# -*- coding: utf-8 -*-
"""落盘组卷四步（plan_v2.md:205-211）：核对 + 哈希。

1. 组卷：plan_v2.md 已是六卷宪法层 + 工程实施层 + 引用索引（头注已含）
2. 核对：逐条 grep 十三红线 / 十二附记 / 八缺席记载 —— 零遗失
3. 哈希：宪法层六卷 SHA256 存档 —— 版本锚点；修改必须走附2修正案
4. 头注：'承重件: 4/4 闭合 | 版本: v2.0 | 修改: 仅限修正案'
"""
import hashlib
import json
import re
import sys
from pathlib import Path

# 2026-12-03：宪法文件路径经 v2/doc_paths.py 解析（doc 目录三阶段整合后已迁移）；
# 宪法正文未改，切片哈希 dd05d187… 不变
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v2.doc_paths import resolve  # noqa: E402

PLAN = resolve("doc/plan/plan_v2.md")
HEADER_NOTE = "承重件: 4/4 闭合"
VERSION_NOTE = "版本: v2.0"
AMEND_NOTE = "修改: 仅限附2修正案程序"

RED_LINES = [f"R{i}" for i in range(1, 14)]
APPENDICES = [f"附{i}" for i in range(1, 13)]
ABSENCES = ["空账本合法", "身体缺席", "代谢缺席", "归因未定", "首次赦免缺席",
             "孩子位拆分", "第四时间所有权差", "承重件清单状态"]


def split_layers(text: str) -> tuple[str, str, str]:
    """切出宪法层（第一部分）、工程层（第二部分）、引用索引（第三部分）。"""
    a = text.index("# 第一部分 · 宪法层")
    b = text.index("# 第二部分 · 工程实施层")
    c = text.index("# 第三部分 · 引用索引")
    return text[a:b], text[b:c], text[c:]


def verify() -> dict:
    text = PLAN.read_text(encoding="utf-8")
    constitution, engineering, index = split_layers(text)
    # 2. 核对：条款在宪法层出现（表格行以 | N | 开头）
    missing_r = [r for r in RED_LINES if not re.search(rf"\|\s*{r}\s*\|", constitution)]
    missing_a = [a for a in APPENDICES if not re.search(rf"\|\s*{a}\s*\|", constitution)]
    missing_x = [x for x in ABSENCES if x not in constitution]
    # 4. 头注
    header_ok = all(n in text[:400] for n in (HEADER_NOTE, VERSION_NOTE, "修正案"))
    # 3. 哈希（宪法层正文，规范化换行）
    digest = hashlib.sha256(constitution.strip().encode("utf-8")).hexdigest()
    out = {
        "red_lines": {"expected": len(RED_LINES), "found": len(RED_LINES) - len(missing_r),
                      "missing": missing_r},
        "appendices": {"expected": len(APPENDICES), "found": len(APPENDICES) - len(missing_a),
                       "missing": missing_a},
        "absences": {"expected": len(ABSENCES), "found": len(ABSENCES) - len(missing_x),
                     "missing": missing_x},
        "header_note": header_ok,
        "constitution_sha256": digest,
        "constitution_chars": len(constitution.strip()),
        "verdict": "PASS" if not (missing_r or missing_a or missing_x) and header_ok else "FAIL",
    }
    return out


if __name__ == "__main__":
    import json
    result = verify()
    if result["verdict"] == "PASS":
        anchor = resolve("doc/plan/plan_v2.constitution.sha256")
        anchor.write_text(
            f"{result['constitution_sha256']}  doc/plan/plan_v2.md (宪法层六卷)\n"
            f"版本: v2.0 | 修改: 仅限附2修正案程序 | 日期: 2026-11-30\n",
            encoding="utf-8")
        print(f"[组卷] 哈希锚点已落盘 -> {anchor}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
