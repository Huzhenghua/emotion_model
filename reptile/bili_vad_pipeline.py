# -*- coding: utf-8 -*-
"""B站评论 → VAD 分析 衔接管线

流程：输入视频链接 → 爬取热门评论（<=100字、去重）→ 逐条过 mia-vad-2b
输出 VAD 与对应评论：MD 报告（reptile/complete/）+ JSON 语料
（doc/language_library/complete/，language_library.v1 schema）。
取值范围：V∈[−1,1]、A∈[0,1]、D∈[0,1]（模型量纲归一化：V÷3、A/D÷4；
断点 ckpt 内保留模型原始量纲 −3~+3 / 0~4，输出时换算）。

断点续跑（长跑纪律）：
  1. 逐条落盘——每完成一条评论立即追加写 JSONL 并 flush；
  2. 单元键稳定——评论单元键 = crc32(归一化文本)，跨进程可复现；
  3. 启动查盘跳过——重跑时自动跳过已分析的评论，从断点继续。
推理为贪心打分（无随机采样），单元级种子规则对本管线不引入随机性，
但单元键仍用 crc32 保证跨进程一致。

用法：
  python bili_vad_pipeline.py                                  # 交互输入链接
  python bili_vad_pipeline.py --url https://www.bilibili.com/video/BVxxxx
  python bili_vad_pipeline.py --url ... --pages 3              # 限爬 3 页热评
"""

import argparse
import datetime
import json
import sys
import zlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
VAD_AUTH = BASE.parent / "VAD_Auth"
sys.path.insert(0, str(VAD_AUTH))
sys.path.insert(0, str(BASE))

from bili_comments import get_bvid_or_aid, bvid_to_aid, fetch_hot_comments  # noqa: E402
from vad_infer import analyze, normalize_text  # noqa: E402

OUT_DIR = BASE / "complete"


def unit_key(text: str) -> str:
    """评论单元键：crc32(归一化文本)，跨进程稳定（不用内置 hash）。"""
    return f"{zlib.crc32(normalize_text(text).encode('utf-8')) & 0xFFFFFFFF:08x}"


def ckpt_path(aid: int) -> Path:
    return OUT_DIR / f"vad_ckpt_av{aid}.jsonl"


def load_ckpt(path: Path) -> dict:
    done = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
                done[rec["key"]] = rec
            except json.JSONDecodeError:
                continue  # 容忍中断产生的半行
    return done


def run_pipeline(url: str, max_pages=None):
    # 1. 解析视频
    bvid, aid = get_bvid_or_aid(url)
    title = ""
    if bvid:
        print(f"识别到 BV 号: {bvid}")
        aid, title = bvid_to_aid(bvid)
    elif aid:
        print(f"识别到 av 号: {aid}")
    else:
        raise SystemExit("无法从链接中解析出 BV 号 / av 号")
    print(f"av{aid}「{title}」")

    # 2. 爬取评论
    comments = fetch_hot_comments(aid, max_pages=max_pages)
    if not comments:
        raise SystemExit("未爬到符合条件的评论")

    # 3. 查盘：跳过已分析单元
    cp = ckpt_path(aid)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = load_ckpt(cp)
    pending = [c for c in comments if unit_key(c["text"]) not in done]
    print(f"断点查盘：评论 {len(comments)} 条，其中已完成 {len(comments) - len(pending)} 条，待分析 {len(pending)} 条")

    # 4. 逐条分析 + 逐结果落盘
    with cp.open("a", encoding="utf-8") as log:
        for i, c in enumerate(pending):
            r = analyze(c["text"])
            rec = {"key": unit_key(c["text"]), **r, "like": c["like"], "author": c["author"]}
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[{i + 1}/{len(pending)}] V={r['valence']:+.2f} A={r['arousal']:.2f} "
                  f"D={r['dominance']:.2f} [{r['sentiment']}/{r['emotion']}] {c['text'][:30]}")

    # 5. 汇总输出 MD + JSON（按热度排序）
    done = load_ckpt(cp)
    results = [done[unit_key(c["text"])] for c in comments if unit_key(c["text"]) in done]
    now = datetime.datetime.now()
    stamp = f"{now:%Y%m%d_%H%M%S}"
    out_md = save_markdown(title, url, aid, results, stamp)
    out_json = save_json(title, url, aid, results, stamp)
    print(f"结果已写入: {out_md}")
    print(f"结果已写入: {out_json}")
    return out_md


def norm_vad(r: dict) -> dict:
    """模型量纲 → 语言库口径：V(−3~+3)÷3→[−1,1]，A(0~4)÷4→[0,1]，D(0~4)÷4→[0,1]。"""
    return {
        "v": round(r["valence"] / 3.0, 2),
        "a": round(r["arousal"] / 4.0, 2),
        "d": round(r["dominance"] / 4.0, 2),
    }


def save_markdown(title: str, url: str, aid: int, results: list, stamp: str) -> Path:
    now = datetime.datetime.now()
    out = OUT_DIR / f"bilibili_vad_{stamp}.md"
    vs = [norm_vad(r)["v"] for r in results]
    mean_v = sum(vs) / len(vs) if vs else 0
    lines = [
        "# B站热门评论 VAD 分析报告",
        "",
        f"- **视频标题**: {title}",
        f"- **视频链接**: {url}",
        f"- **av 号**: av{aid}",
        f"- **分析时间**: {now:%Y-%m-%d %H:%M:%S}",
        f"- **模型**: mia-vad-2b",
        f"- **取值范围**: V=效价[−1,1]，A=唤醒[0,1]，D=支配[0,1]（模型量纲归一化：V÷3、A/D÷4）",
        f"- **评论数量**: {len(results)}",
        f"- **效价均值**: {mean_v:+.2f}",
        "",
        "| # | 评论 | V | A | D | 三分类 | 主导情绪 | 强度(0~3) | 点赞 |",
        "|---|------|---|---|---|--------|----------|------|------|",
    ]
    for i, r in enumerate(results, 1):
        t = r["text"].replace("|", "\\|").replace("\n", " ")
        n = norm_vad(r)
        lines.append(f"| {i} | {t} | {n['v']:+.2f} | {n['a']:.2f} | {n['d']:.2f} "
                     f"| {r['sentiment']} | {r['emotion']} | {r['intensity']:.2f} | {r['like']} |")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


LIB_JSON_DIR = Path(r"D:\Program Files (x86)\Trae_project\emotion_model\doc\language_library\complete")


def save_json(title: str, url: str, aid: int, results: list, stamp: str) -> Path:
    """按 language_library.v1 schema 输出归一化 VAD 语料（匿名化：不含用户名）。"""
    LIB_JSON_DIR.mkdir(parents=True, exist_ok=True)
    out = LIB_JSON_DIR / f"bilibili_vad_{stamp}.json"
    entries = []
    for i, r in enumerate(results, 1):
        n = norm_vad(r)
        entries.append({
            "id": i,
            "likes": r["like"],
            "chars": len(r["text"]),
            "text": r["text"],
            **n,
        })
    doc = {
        "schema": "language_library.v1",
        "source_platform": "bilibili",
        "source_context": f"av{aid}「{title}」热评区（{url}）",
        "source_pipeline": "reptile/bili_vad_pipeline.py（爬取+去重+≤100字，mia-vad-2b 批量 VAD）",
        "converted_at": stamp,
        "axes": {
            "v": "效价 valence，-1..1",
            "a": "唤醒 arousal，0..1",
            "d": "控制感 dominance，0..1",
        },
        "annotation": {
            "coding": "ai_model",
            "coder": "mia-vad-2b",
            "cross_checked": False,
            "note": "AI 模型批量标注：只作交叉筛不作裁判（现行纪律），未过 κ 交叉标定不得作试点 G0 判据材料",
        },
        "anonymization": "条目仅含评论文本/点赞数/字数，无用户名/@提及等可识别信息；原文逐字保留",
        "count": len(entries),
        "entries": entries,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="B站评论 VAD 管线")
    ap.add_argument("--url", help="视频链接；不给则交互输入")
    ap.add_argument("--pages", type=int, default=None, help="限爬页数（每页20条热评）")
    args = ap.parse_args()
    url = args.url or input("请输入目标视频链接: ").strip()
    run_pipeline(url, max_pages=args.pages)


if __name__ == "__main__":
    main()
