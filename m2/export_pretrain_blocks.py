# -*- coding: utf-8 -*-
"""训练前文本块导出（只读）：160 主批分 4 块、40 试点 1 块、手册/简报/补2 分块，
每块带首行头（文件名|块n/N|本块行数|首id-末id|本块文本SHA256），并抽 10 行逐行哈希。
只导出到 doc/12月阶段/导出块_20261215/，不改源文件、不训练、不代发。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/workspace")
OUT = ROOT / "doc/12月阶段/导出块_20261215"
D = ROOT / "doc/12月阶段"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load(path: Path) -> list[str]:
    return [l.rstrip("\r\n") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_block(fname: str, n: int, total: int, lines: list[str], first_id: str, last_id: str) -> Path:
    body = "\n".join(lines)
    h = sha(body + "\n")
    header = f"{fname} | 块 {n}/{total} | 本块行数 {len(lines)} | 首id–末id {first_id}–{last_id} | 本块文本SHA-256 {h}"
    p = OUT / f"{fname}.block{n:02d}of{total:02d}.txt"
    p.write_text(header + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return p


def export_jsonl(src: Path, out_name: str, per_block: int, transform) -> list[Path]:
    raw = load(src)
    blocks = [raw[i:i + per_block] for i in range(0, len(raw), per_block)]
    paths = []
    for i, b in enumerate(blocks, 1):
        conv = [json.dumps(transform(json.loads(ln)), ensure_ascii=False, separators=(",", ":")) for ln in b]
        fid = json.loads(b[0])["id"]
        lid = json.loads(b[-1])["id"]
        paths.append(write_block(out_name, i, len(blocks), conv, fid, lid))
    return paths


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    def gen160(r):
        return {"id": r["id"], "text": r["text"], "v": None, "a": None}

    def pilot(r):
        return {"id": r["id"], "text": r["text"], "v": r["v_label"], "a": r["a_label"], "src": "coder2_recode_human_v1.1"}

    gen_blocks = export_jsonl(D / "scenarios_gen_160.jsonl", "160主批", 40, gen160)
    pilot_blocks = export_jsonl(D / "recode_coder2_result_40.jsonl", "40试点主标注口径", 40, pilot)

    manual = load(D / "标注手册_v1_1_修订冻结版_20261213.md")
    manual_blocks = [write_block("手册v1.1", 1, 1, manual, "—", "—")]

    brief = load(D / "执行简报_v2.0_已授权_20261215.md")
    brief_blocks = []
    chunks = [brief[i:i + 120] for i in range(0, len(brief), 120)]
    for i, c in enumerate(chunks, 1):
        brief_blocks.append(write_block("简报v2.0已授权", i, len(chunks), c, "—", "—"))

    patch2 = [
        "【补2：评估锚降级（人类盲标不可用）】",
        "- 评估集改为：40 条试点（既有人类标注）。40 条继续禁入训练/few-shot/调参。",
        "- 步骤 3 改为：四个模型（微调部署件、Hy4、GLM5.3、Qwen3-14B-AWQ 零样本）同题跑 40 条并封存。Hy4/GLM 既有输出若 prompt/参数 SHA 一致可复用。",
        "- 步骤 4（等待人类盲标）取消；步骤 5 签发可在步骤 3 完成后立即做。",
        "- 步骤 8 改为：在 40 条上计算 κ_v/κ_a（vs 人类主标注口径）、WSD、a 维专项、人类站队，四方同锚对比。",
        "- 步骤 9 判定三选一保留，结果一律标“参考级”（n=40、试点曾用于定阈值/手册，偏乐观）；不得写正式“通过”。",
        "- 数据经文本转手：按行数 + id 序列 + 抽 10 行逐行哈希核对，不按整文件 SHA。",
    ]
    patch2_blocks = [write_block("补2", 1, 1, patch2, "—", "—")]

    rows = []
    for src, out_name in [(D / "scenarios_gen_160.jsonl", "160主批"), (D / "recode_coder2_result_40.jsonl", "40试点主标注口径")]:
        lines = load(src)[:10]
        for ln in lines:
            o = json.loads(ln)
            rows.append(f"{out_name} | id={o['id']} | 行SHA-256={sha(ln)}")
    (OUT / "逐行哈希_抽10行.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = {
        "160主批块数": len(gen_blocks),
        "40试点块数": len(pilot_blocks),
        "手册块数": len(manual_blocks),
        "简报块数": len(brief_blocks),
        "补2块数": len(patch2_blocks),
        "逐行哈希": 1,
        "配置块": 0,
        "标缺": "Hy4/GLM5.3 无独立配置文件；160 主批无 v/a 标签（v:null,a:null 占位，非编数）",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
